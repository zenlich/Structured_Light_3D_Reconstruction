#include "structured_light.h"
#include <array>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <regex>

namespace fs = std::filesystem;
namespace slr {

namespace {

constexpr double kTwoPi = 2.0 * CV_PI;

long long gcdll(long long a, long long b) {
    while (b != 0) {
        long long t = a % b;
        a = b;
        b = t;
    }
    return std::abs(a);
}

long long lcmll(long long a, long long b) {
    if (a == 0 || b == 0) return 0;
    return a / gcdll(a, b) * b;
}

double wrappedDistance(double value, double reference, double period) {
    double diff = std::fmod(value - reference, period);
    if (diff < 0.0) diff += period;
    if (diff > period * 0.5) diff -= period;
    return diff;
}

bool isMonotonicEnough(const std::vector<std::pair<float, int>>& samples) {
    if (samples.size() < 8) return false;
    int positive = 0;
    int negative = 0;
    for (size_t i = 1; i < samples.size(); ++i) {
        float delta = samples[i].first - samples[i - 1].first;
        if (delta > 0.0f) positive++;
        else if (delta < 0.0f) negative++;
    }
    int decisive = std::max(positive, negative);
    int total = positive + negative;
    return total >= 6 && decisive * 10 >= total * 7;
}

bool buildMonotonicRowSamples(const cv::Mat& phaseMap,
                              const cv::Mat& validMask,
                              int y,
                              float monotonicTolerance,
                              std::vector<std::pair<float, int>>& samples,
                              bool& increasing) {
    samples.clear();
    samples.reserve(static_cast<size_t>(phaseMap.cols));
    for (int x = 0; x < phaseMap.cols; ++x) {
        if (!validMask.empty() && validMask.at<uchar>(y, x) == 0) continue;
        float phase = phaseMap.at<float>(y, x);
        if (!std::isfinite(phase)) continue;
        samples.emplace_back(phase, x);
    }
    if (samples.size() < 8) return false;

    std::sort(samples.begin(), samples.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    std::vector<std::pair<float, int>> filtered;
    filtered.reserve(samples.size());
    for (const auto& sample : samples) {
        if (filtered.empty()) {
            filtered.push_back(sample);
            continue;
        }

        if (std::abs(sample.first - filtered.back().first) <= monotonicTolerance) {
            filtered.back().first = 0.5f * (filtered.back().first + sample.first);
            filtered.back().second = static_cast<int>(std::lround(
                0.5f * static_cast<float>(filtered.back().second + sample.second)));
        } else {
            filtered.push_back(sample);
        }
    }

    if (filtered.size() < 8) return false;
    increasing = true;
    samples.swap(filtered);
    return true;
}

bool interpolateMatchingColumn(const std::vector<std::pair<float, int>>& rowSamples,
                               float projectorCoord,
                               bool increasing,
                               float phaseTolerance,
                               float& matchedColumn) {
    if (rowSamples.size() < 2) return false;

    auto phaseKey = [increasing](float value) {
        return increasing ? value : -value;
    };

    const float target = phaseKey(projectorCoord);
    const float first = phaseKey(rowSamples.front().first);
    const float last = phaseKey(rowSamples.back().first);
    if (target < first - phaseTolerance || target > last + phaseTolerance) {
        return false;
    }

    auto it = std::lower_bound(
        rowSamples.begin(), rowSamples.end(), target,
        [&phaseKey](const std::pair<float, int>& sample, float value) {
            return phaseKey(sample.first) < value;
        });

    if (it == rowSamples.begin()) {
        if (std::abs(it->first - projectorCoord) > phaseTolerance) return false;
        matchedColumn = static_cast<float>(it->second);
        return true;
    }
    if (it == rowSamples.end()) {
        if (std::abs(rowSamples.back().first - projectorCoord) > phaseTolerance) return false;
        matchedColumn = static_cast<float>(rowSamples.back().second);
        return true;
    }

    const auto& s0 = *(it - 1);
    const auto& s1 = *it;
    float denom = s1.first - s0.first;
    if (std::abs(denom) < 1e-6f) {
        float error0 = std::abs(s0.first - projectorCoord);
        float error1 = std::abs(s1.first - projectorCoord);
        if (std::min(error0, error1) > phaseTolerance) return false;
        matchedColumn = error0 <= error1 ? static_cast<float>(s0.second)
                                         : static_cast<float>(s1.second);
        return true;
    }

    float alpha = (projectorCoord - s0.first) / denom;
    if (alpha < -0.05f || alpha > 1.05f) return false;

    float interpolatedPhase = s0.first + alpha * denom;
    if (std::abs(interpolatedPhase - projectorCoord) > phaseTolerance) return false;

    matchedColumn = static_cast<float>(s0.second) +
                    alpha * static_cast<float>(s1.second - s0.second);
    return true;
}

bool isFinitePoint(const cv::Vec3f& p) {
    return std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]);
}

float pointDistance(const cv::Vec3f& a, const cv::Vec3f& b) {
    return cv::norm(a - b);
}

float medianValue(std::vector<float> values) {
    if (values.empty()) return 0.0f;
    const size_t mid = values.size() / 2;
    std::nth_element(values.begin(), values.begin() + mid, values.end());
    float median = values[mid];
    if (values.size() % 2 == 0) {
        std::nth_element(values.begin(), values.begin() + mid - 1, values.end());
        median = 0.5f * (median + values[mid - 1]);
    }
    return median;
}

bool triangleWithinThreshold(const cv::Vec3f& a, const cv::Vec3f& b, const cv::Vec3f& c,
                             float maxEdgeLength) {
    return pointDistance(a, b) <= maxEdgeLength &&
           pointDistance(a, c) <= maxEdgeLength &&
           pointDistance(b, c) <= maxEdgeLength;
}

} // namespace

bool loadParameterFile(const std::string& path, std::map<std::string, double>& params) {
    std::ifstream file(path);
    if (!file.is_open()) {
        return false;
    }
    std::string line;
    std::regex pattern(R"((\w+)\s*=\s*([0-9.+\-eE]+);)");
    while (std::getline(file, line)) {
        std::smatch match;
        if (std::regex_search(line, match, pattern)) {
            params[match[1]] = std::stod(match[2]);
        }
    }
    return true;
}

bool loadStripeParams(const std::string& stripeDir, StripeParams& params, std::string& imageDir) {
    std::map<std::string, double> rawParams;
    fs::path paramPath = fs::path(stripeDir) / "条纹参数.txt";
    if (!loadParameterFile(paramPath.string(), rawParams)) {
        std::cerr << "Failed to load stripe parameter file: " << paramPath << std::endl;
        return false;
    }

    if (!rawParams.count("N")) {
        std::cerr << "Stripe parameter file is missing N." << std::endl;
        return false;
    }
    params.phaseShiftSteps = std::max(1, static_cast<int>(std::lround(rawParams["N"])));
    params.minModulation = rawParams.count("B_min") ? rawParams["B_min"] : 0.0;
    params.periods.clear();

    for (int index = 1;; ++index) {
        std::string key = "T" + std::to_string(index);
        auto it = rawParams.find(key);
        if (it == rawParams.end()) break;
        params.periods.push_back(it->second);
    }
    if (params.periods.empty()) {
        std::cerr << "Stripe parameter file does not define any fringe periods." << std::endl;
        return false;
    }

    fs::path directPath = fs::path(stripeDir);
    fs::path actualPhasePath = directPath / "实际相位";
    if (fs::exists(actualPhasePath) && fs::is_directory(actualPhasePath)) {
        imageDir = actualPhasePath.string();
    } else {
        imageDir = directPath.string();
    }
    return true;
}

static float loadSquareSizeFromCalibrationDir(const std::string& calibDir, float fallbackSquareSize) {
    std::regex pattern(R"(角点间距([0-9]+(?:\.[0-9]+)?)mm)");
    for (const auto& entry : fs::directory_iterator(calibDir)) {
        if (!entry.is_regular_file()) continue;
        const std::string name = entry.path().filename().string();
        std::smatch match;
        if (std::regex_search(name, match, pattern)) {
            return std::stof(match[1].str());
        }
    }
    return fallbackSquareSize;
}

std::vector<std::string> sortedImageFiles(const std::string& directory,
                                          const std::string& prefix,
                                          const std::string& suffix) {
    std::vector<std::pair<int, std::string>> files;
    for (const auto& entry : fs::directory_iterator(directory)) {
        if (!entry.is_regular_file()) continue;
        const std::string name = entry.path().filename().string();
        if (name.rfind(prefix, 0) != 0) continue;
        if (!suffix.empty() && entry.path().extension() != suffix) continue;
        std::string numeric = name.substr(prefix.size());
        if (!numeric.empty() && std::isdigit(numeric[0])) {
            int index = std::stoi(numeric);
            files.emplace_back(index, entry.path().string());
        }
    }
    std::sort(files.begin(), files.end(), [](auto& a, auto& b) { return a.first < b.first; });
    std::vector<std::string> result;
    for (auto& item : files) result.push_back(item.second);
    return result;
}

static std::vector<cv::Point3f> createChessboardObjectPoints(const cv::Size& boardSize, float squareSize) {
    std::vector<cv::Point3f> points;
    points.reserve(boardSize.area());
    for (int i = 0; i < boardSize.height; ++i) {
        for (int j = 0; j < boardSize.width; ++j) {
            points.emplace_back(j * squareSize, i * squareSize, 0.0f);
        }
    }
    return points;
}

bool detectChessboardCorners(const std::vector<cv::Mat>& images, cv::Size& boardSize,
                             std::vector<std::vector<cv::Point2f>>& imagePoints) {
    const std::vector<cv::Size> candidates = {{9, 6}, {7, 6}, {8, 6}, {10, 7}, {11, 8}, {12, 9}};
    int bestMatches = -1;
    cv::Size bestSize;
    std::vector<std::vector<cv::Point2f>> bestPoints;

    for (const auto& candidate : candidates) {
        std::vector<std::vector<cv::Point2f>> pointsAll;
        int goodCount = 0;
        for (const auto& image : images) {
            std::vector<cv::Point2f> corners;
            bool found = cv::findChessboardCorners(image, candidate, corners,
                                                   cv::CALIB_CB_ADAPTIVE_THRESH | cv::CALIB_CB_NORMALIZE_IMAGE);
            if (found) {
                cv::Mat gray;
                if (image.channels() == 3) {
                    cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
                } else {
                    gray = image;
                }
                cv::cornerSubPix(gray, corners, {11, 11}, {-1, -1},
                                 {cv::TermCriteria(cv::TermCriteria::EPS + cv::TermCriteria::MAX_ITER, 30, 0.1)});
                pointsAll.push_back(corners);
                goodCount++;
            }
        }
        if (goodCount > bestMatches) {
            bestMatches = goodCount;
            bestSize = candidate;
            bestPoints = pointsAll;
        }
    }

    if (bestMatches <= 0) {
        std::cerr << "No valid chessboard corners found with candidate sizes." << std::endl;
        return false;
    }

    boardSize = bestSize;
    imagePoints = std::move(bestPoints);
    return true;
}

static bool findCorners(const cv::Mat& image, const cv::Size& boardSize, std::vector<cv::Point2f>& corners) {
    cv::Mat gray = image;
    if (image.channels() == 3) {
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    }
    bool found = cv::findChessboardCorners(gray, boardSize, corners,
                                           cv::CALIB_CB_ADAPTIVE_THRESH | cv::CALIB_CB_NORMALIZE_IMAGE);
    if (!found) return false;
    cv::cornerSubPix(gray, corners, {11, 11}, {-1, -1},
                     {cv::TermCriteria(cv::TermCriteria::EPS + cv::TermCriteria::MAX_ITER, 30, 0.1)});
    return true;
}

static std::vector<double> computePerViewReprojectionErrors(
    const std::vector<std::vector<cv::Point3f>>& objectPoints,
    const std::vector<std::vector<cv::Point2f>>& imagePoints,
    const std::vector<cv::Mat>& rvecs,
    const std::vector<cv::Mat>& tvecs,
    const cv::Mat& cameraMatrix,
    const cv::Mat& distCoeffs) {
    std::vector<double> errors(objectPoints.size(), 0.0);
    for (size_t i = 0; i < objectPoints.size(); ++i) {
        std::vector<cv::Point2f> projectedPoints;
        cv::projectPoints(objectPoints[i], rvecs[i], tvecs[i], cameraMatrix, distCoeffs, projectedPoints);
        double error = cv::norm(imagePoints[i], projectedPoints, cv::NORM_L2);
        errors[i] = std::sqrt(error * error / static_cast<double>(projectedPoints.size()));
    }
    return errors;
}

static double medianOfVector(std::vector<double> values) {
    if (values.empty()) return 0.0;
    size_t mid = values.size() / 2;
    std::nth_element(values.begin(), values.begin() + mid, values.end());
    double median = values[mid];
    if (values.size() % 2 == 0) {
        std::nth_element(values.begin(), values.begin() + mid - 1, values.end());
        median = 0.5 * (median + values[mid - 1]);
    }
    return median;
}

static bool calibrateSingleCamera(
    const std::string& label,
    const std::vector<std::vector<cv::Point3f>>& objectPoints,
    const std::vector<std::vector<cv::Point2f>>& imagePoints,
    const cv::Size& imageSize,
    cv::Mat& cameraMatrix,
    cv::Mat& distCoeffs,
    std::vector<double>* outViewErrors = nullptr) {
    std::vector<cv::Mat> rvecs;
    std::vector<cv::Mat> tvecs;
    cameraMatrix = cv::initCameraMatrix2D(objectPoints, imagePoints, imageSize, 0.0);
    cameraMatrix.at<double>(1, 1) = cameraMatrix.at<double>(0, 0);
    distCoeffs = cv::Mat::zeros(5, 1, CV_64F);

    const int flags = cv::CALIB_FIX_ASPECT_RATIO |
                  cv::CALIB_ZERO_TANGENT_DIST|
                  //cv::CALIB_FIX_K1 |  // 强制 k1 = 0
                  cv::CALIB_FIX_K2 |  // 强制 k2 = 0
                  cv::CALIB_FIX_K3;   // 强制 k3 = 0
    double rms = cv::calibrateCamera(objectPoints, imagePoints, imageSize,
                                     cameraMatrix, distCoeffs, rvecs, tvecs, flags,
                                     cv::TermCriteria(cv::TermCriteria::EPS + cv::TermCriteria::MAX_ITER, 60, 1e-6));
    std::vector<double> viewErrors = computePerViewReprojectionErrors(
        objectPoints, imagePoints, rvecs, tvecs, cameraMatrix, distCoeffs);
    if (outViewErrors != nullptr) {
        *outViewErrors = viewErrors;
    }
    const double medianError = medianOfVector(viewErrors);
    std::cout << label << " camera RMS: " << rms
              << ", median view error: " << medianError << std::endl;
    for (size_t i = 0; i < viewErrors.size(); ++i) {
        std::cout << "  " << label << " view " << i
                  << " reprojection error: " << viewErrors[i] << std::endl;
    }
    return true;
}

bool stereoCalibration(const std::string& calibDir, const cv::Size& boardSize,
                       cv::Size& imageSize,
                       cv::Mat& cameraMatrixL, cv::Mat& distCoeffsL,
                       cv::Mat& cameraMatrixR, cv::Mat& distCoeffsR,
                       cv::Mat& R, cv::Mat& T, cv::Mat& E, cv::Mat& F) {
    auto leftFiles = sortedImageFiles(calibDir, "calib_L_", ".bmp");
    auto rightFiles = sortedImageFiles(calibDir, "calib_R_", ".bmp");
    if (leftFiles.empty() || rightFiles.empty() || leftFiles.size() != rightFiles.size()) {
        std::cerr << "Calibration image pairs not found or mismatch." << std::endl;
        return false;
    }

    std::vector<std::vector<cv::Point2f>> leftPoints, rightPoints;
    std::vector<std::vector<cv::Point3f>> objectPoints;
    imageSize = cv::Size(0, 0);
    const float squareSize = loadSquareSizeFromCalibrationDir(calibDir, 9.5f);

    for (size_t i = 0; i < leftFiles.size(); ++i) {
        cv::Mat leftImg = cv::imread(leftFiles[i], cv::IMREAD_GRAYSCALE);
        cv::Mat rightImg = cv::imread(rightFiles[i], cv::IMREAD_GRAYSCALE);
        if (leftImg.empty() || rightImg.empty()) {
            std::cerr << "Unable to load calibration image pair: " << leftFiles[i] << " / " << rightFiles[i] << std::endl;
            return false;
        }
        if (imageSize == cv::Size(0, 0)) imageSize = leftImg.size();

        std::vector<cv::Point2f> leftCorners, rightCorners;
        if (!findCorners(leftImg, boardSize, leftCorners) || !findCorners(rightImg, boardSize, rightCorners)) {
            continue;
        }
        if (leftCorners.size() != rightCorners.size()) {
            continue;
        }
        leftPoints.push_back(leftCorners);
        rightPoints.push_back(rightCorners);
        objectPoints.push_back(createChessboardObjectPoints(boardSize, squareSize));
    }

    if (leftPoints.size() < 5 || rightPoints.size() < 5 || objectPoints.size() < 5) {
        std::cerr << "Not enough valid calibration views: " << leftPoints.size() << std::endl;
        return false;
    }

    std::vector<double> leftViewErrors;
    std::vector<double> rightViewErrors;
    if (!calibrateSingleCamera("Left", objectPoints, leftPoints, imageSize,
                               cameraMatrixL, distCoeffsL, &leftViewErrors) ||
        !calibrateSingleCamera("Right", objectPoints, rightPoints, imageSize,
                               cameraMatrixR, distCoeffsR, &rightViewErrors)) {
        return false;
    }
    const double leftMedianError = medianOfVector(leftViewErrors);
    const double rightMedianError = medianOfVector(rightViewErrors);
    const double leftThreshold = std::max(0.6, leftMedianError * 1.5);
    const double rightThreshold = std::max(0.6, rightMedianError * 1.5);

    std::vector<std::vector<cv::Point3f>> filteredObjectPoints;
    std::vector<std::vector<cv::Point2f>> filteredLeftPoints;
    std::vector<std::vector<cv::Point2f>> filteredRightPoints;
    for (size_t i = 0; i < objectPoints.size(); ++i) {
        if (leftViewErrors[i] > leftThreshold || rightViewErrors[i] > rightThreshold) {
            std::cout << "Reject calibration view " << i
                      << " due to reprojection error. left=" << leftViewErrors[i]
                      << ", right=" << rightViewErrors[i] << std::endl;
            continue;
        }
        filteredObjectPoints.push_back(objectPoints[i]);
        filteredLeftPoints.push_back(leftPoints[i]);
        filteredRightPoints.push_back(rightPoints[i]);
    }
    if (filteredObjectPoints.size() < 5) {
        std::cerr << "Too few calibration views remain after filtering: "
                  << filteredObjectPoints.size() << std::endl;
        return false;
    }

    if (!calibrateSingleCamera("Left filtered", filteredObjectPoints, filteredLeftPoints,
                               imageSize, cameraMatrixL, distCoeffsL) ||
        !calibrateSingleCamera("Right filtered", filteredObjectPoints, filteredRightPoints,
                               imageSize, cameraMatrixR, distCoeffsR)) {
        return false;
    }

    double rmsStereo = cv::stereoCalibrate(filteredObjectPoints, filteredLeftPoints, filteredRightPoints,
                                           cameraMatrixL, distCoeffsL,
                                           cameraMatrixR, distCoeffsR,
                                           imageSize, R, T, E, F,
                                           cv::CALIB_USE_INTRINSIC_GUESS,
                                           cv::TermCriteria(cv::TermCriteria::EPS + cv::TermCriteria::MAX_ITER, 80, 1e-6));
    std::cout << "Stereo calibration RMS error: " << rmsStereo
              << ", views used: " << filteredObjectPoints.size()
              << ", square size(mm): " << squareSize << std::endl;
    return true;
}

bool saveCalibration(const std::string& path,
                     const cv::Mat& cameraMatrixL, const cv::Mat& distCoeffsL,
                     const cv::Mat& cameraMatrixR, const cv::Mat& distCoeffsR,
                     const cv::Mat& R, const cv::Mat& T,
                     const cv::Mat& E, const cv::Mat& F,
                     const cv::Size& imageSize) {
    cv::FileStorage fs(path, cv::FileStorage::WRITE);
    if (!fs.isOpened()) return false;
    fs << "imageWidth" << imageSize.width;
    fs << "imageHeight" << imageSize.height;
    fs << "cameraMatrixL" << cameraMatrixL;
    fs << "distCoeffsL" << distCoeffsL;
    fs << "cameraMatrixR" << cameraMatrixR;
    fs << "distCoeffsR" << distCoeffsR;
    fs << "R" << R;
    fs << "T" << T;
    fs << "E" << E;
    fs << "F" << F;
    return true;
}

bool loadCalibration(const std::string& path,
                     cv::Mat& cameraMatrixL, cv::Mat& distCoeffsL,
                     cv::Mat& cameraMatrixR, cv::Mat& distCoeffsR,
                     cv::Mat& R, cv::Mat& T, cv::Mat& E, cv::Mat& F,
                     cv::Size& imageSize) {
    cv::FileStorage fs(path, cv::FileStorage::READ);
    if (!fs.isOpened()) return false;
    int width = 0, height = 0;
    fs["imageWidth"] >> width;
    fs["imageHeight"] >> height;
    imageSize = {width, height};
    fs["cameraMatrixL"] >> cameraMatrixL;
    fs["distCoeffsL"] >> distCoeffsL;
    fs["cameraMatrixR"] >> cameraMatrixR;
    fs["distCoeffsR"] >> distCoeffsR;
    fs["R"] >> R;
    fs["T"] >> T;
    fs["E"] >> E;
    fs["F"] >> F;
    return true;
}

cv::Mat computeWrappedPhaseNStep(const std::vector<cv::Mat>& images, cv::Mat* modulation) {
    if (images.empty()) {
        throw std::runtime_error("Phase group must contain at least one image.");
    }
    const int steps = static_cast<int>(images.size());
    cv::Mat sumSin;
    cv::Mat sumCos;
    for (int i = 0; i < steps; ++i) {
        cv::Mat floatImg;
        if (images[i].channels() == 3) {
            cv::cvtColor(images[i], floatImg, cv::COLOR_BGR2GRAY);
        } else {
            images[i].convertTo(floatImg, CV_32F);
        }
        if (floatImg.type() != CV_32F) floatImg.convertTo(floatImg, CV_32F);

        const double angle = kTwoPi * static_cast<double>(i) / static_cast<double>(steps);
        cv::Mat weightedSin = floatImg * static_cast<float>(std::sin(angle));
        cv::Mat weightedCos = floatImg * static_cast<float>(std::cos(angle));
        if (sumSin.empty()) {
            sumSin = weightedSin;
            sumCos = weightedCos;
        } else {
            sumSin += weightedSin;
            sumCos += weightedCos;
        }
    }

    cv::Mat wrapped;
    cv::phase(sumCos, -sumSin, wrapped);
    if (modulation != nullptr) {
        cv::magnitude(sumCos, sumSin, *modulation);
        *modulation = *modulation * static_cast<float>(2.0 / static_cast<double>(steps));
    }
    return wrapped;
}

cv::Mat computeValidMask(const std::vector<cv::Mat>& modulationMaps, double minModulation) {
    if (modulationMaps.empty()) return cv::Mat();

    cv::Mat validMask(modulationMaps.front().size(), CV_8U, cv::Scalar(255));
    for (const cv::Mat& modulation : modulationMaps) {
        cv::Mat localMask;
        cv::compare(modulation, minModulation, localMask, cv::CMP_GE);
        cv::bitwise_and(validMask, localMask, validMask);
    }
    return validMask;
}

cv::Mat computeAbsolutePhase(const std::vector<cv::Mat>& wrappedPhases,
                             const std::vector<double>& periods,
                             const cv::Mat& validMask) {
    if (wrappedPhases.empty() || wrappedPhases.size() != periods.size()) {
        throw std::runtime_error("Wrapped phase count must match period count.");
    }

    std::vector<long long> integerPeriods;
    integerPeriods.reserve(periods.size());
    for (double period : periods) {
        long long rounded = static_cast<long long>(std::llround(period));
        if (std::abs(period - static_cast<double>(rounded)) > 1e-6 || rounded <= 0) {
            throw std::runtime_error("Fringe periods must be positive integers.");
        }
        integerPeriods.push_back(rounded);
    }

    const double referencePeriod = periods.front();
    const double projectorWidth = static_cast<double>(wrappedPhases.front().cols);
    cv::Mat absolutePhase(wrappedPhases.front().size(), CV_32F,
                          cv::Scalar(std::numeric_limits<float>::quiet_NaN()));

    for (int y = 0; y < absolutePhase.rows; ++y) {
        for (int x = 0; x < absolutePhase.cols; ++x) {
            if (!validMask.empty() && validMask.at<uchar>(y, x) == 0) {
                continue;
            }

            std::vector<double> residues(periods.size(), 0.0);
            for (size_t i = 0; i < periods.size(); ++i) {
                residues[i] = wrappedPhases[i].at<float>(y, x) * periods[i] / kTwoPi;
            }

            double bestCoord = residues[0];
            double bestError = std::numeric_limits<double>::max();
            int kMin = static_cast<int>(std::floor((0.0 - residues[0]) / referencePeriod)) - 1;
            int kMax = static_cast<int>(std::ceil(((projectorWidth - 1.0) - residues[0]) / referencePeriod)) + 1;
            for (int k = kMin; k <= kMax; ++k) {
                double candidate = residues[0] + static_cast<double>(k) * referencePeriod;
                if (candidate < 0.0 || candidate >= projectorWidth) {
                    continue;
                }
                double error = 0.0;
                for (size_t i = 1; i < periods.size(); ++i) {
                    double diff = wrappedDistance(candidate, residues[i], periods[i]);
                    error += diff * diff;
                }
                if (error < bestError) {
                    bestError = error;
                    bestCoord = candidate;
                }
            }

            if (bestError == std::numeric_limits<double>::max()) {
                continue;
            }
            absolutePhase.at<float>(y, x) = static_cast<float>(bestCoord * kTwoPi / referencePeriod);
        }
    }
    return absolutePhase;
}

cv::Mat normalizePhaseForDisplay(const cv::Mat& phase) {
    cv::Mat display;
    cv::Mat finiteMask = phase == phase;
    if (cv::countNonZero(finiteMask) == 0) {
        return cv::Mat(phase.size(), CV_8U, cv::Scalar(0));
    }

    double minValue = 0.0;
    double maxValue = 0.0;
    cv::minMaxLoc(phase, &minValue, &maxValue, nullptr, nullptr, finiteMask);
    if (maxValue <= minValue) {
        display = cv::Mat(phase.size(), CV_8U, cv::Scalar(0));
        return display;
    }

    cv::Mat safePhase = phase.clone();
    safePhase.setTo(minValue, ~finiteMask);
    cv::normalize(safePhase, display, 0, 255, cv::NORM_MINMAX);
    display.convertTo(display, CV_8U);
    display.setTo(0, ~finiteMask);
    return display;
}

static cv::Mat normalizePhaseForDisplay(const cv::Mat& phase, const cv::Mat& validMask,
                                        double minValue, double maxValue) {
    if (phase.empty()) return cv::Mat();

    cv::Mat finiteMask = phase == phase;
    cv::Mat combinedMask;
    if (validMask.empty()) {
        combinedMask = finiteMask;
    } else {
        cv::bitwise_and(validMask, finiteMask, combinedMask);
    }
    if (cv::countNonZero(combinedMask) == 0) {
        return cv::Mat(phase.size(), CV_8U, cv::Scalar(0));
    }

    if (!(maxValue > minValue)) {
        cv::minMaxLoc(phase, &minValue, &maxValue, nullptr, nullptr, combinedMask);
    }
    if (!(maxValue > minValue)) {
        return cv::Mat(phase.size(), CV_8U, cv::Scalar(0));
    }

    cv::Mat safePhase = phase.clone();
    safePhase.setTo(minValue, ~combinedMask);

    cv::Mat display;
    safePhase.convertTo(display, CV_32F, 255.0 / (maxValue - minValue),
                        -minValue * 255.0 / (maxValue - minValue));
    display.convertTo(display, CV_8U);
    display.setTo(0, ~combinedMask);
    return display;
}

static void savePhaseDebugImage(const std::string& path, const cv::Mat& phase, const cv::Mat& validMask = cv::Mat(),
                                double minValue = std::numeric_limits<double>::quiet_NaN(),
                                double maxValue = std::numeric_limits<double>::quiet_NaN()) {
    cv::Mat display = normalizePhaseForDisplay(phase, validMask, minValue, maxValue);
    if (!display.empty()) {
        cv::imwrite(path, display);
    }
}

bool savePointCloudPLY(const std::string& path, const cv::Mat& points, const cv::Mat& colors) {
    std::ofstream file(path);
    if (!file.is_open()) return false;

    cv::Mat vertexIndex(points.size(), CV_32S, cv::Scalar(-1));
    std::vector<cv::Vec3f> vertices;
    std::vector<cv::Vec3b> vertexColors;
    vertices.reserve(points.total());
    vertexColors.reserve(points.total());

    for (int y = 0; y < points.rows; ++y) {
        for (int x = 0; x < points.cols; ++x) {
            const cv::Vec3f& p = points.at<cv::Vec3f>(y, x);
            if (!isFinitePoint(p)) continue;
            vertexIndex.at<int>(y, x) = static_cast<int>(vertices.size());
            vertices.push_back(p);
            vertexColors.push_back(colors.empty() ? cv::Vec3b(255, 255, 255) : colors.at<cv::Vec3b>(y, x));
        }
    }

    std::vector<float> neighborEdgeLengths;
    neighborEdgeLengths.reserve(points.total() * 2);
    for (int y = 0; y < points.rows; ++y) {
        for (int x = 0; x < points.cols; ++x) {
            const cv::Vec3f& p = points.at<cv::Vec3f>(y, x);
            if (!isFinitePoint(p)) continue;
            if (x + 1 < points.cols) {
                const cv::Vec3f& pr = points.at<cv::Vec3f>(y, x + 1);
                if (isFinitePoint(pr)) neighborEdgeLengths.push_back(pointDistance(p, pr));
            }
            if (y + 1 < points.rows) {
                const cv::Vec3f& pd = points.at<cv::Vec3f>(y + 1, x);
                if (isFinitePoint(pd)) neighborEdgeLengths.push_back(pointDistance(p, pd));
            }
        }
    }

    const float medianEdgeLength = medianValue(neighborEdgeLengths);
    const float maxEdgeLength = medianEdgeLength > 0.0f ? medianEdgeLength * 6.0f
                                                        : std::numeric_limits<float>::max();


    std::vector<std::array<int, 3>> faces;
    faces.reserve(points.total() * 2);
    for (int y = 0; y + 1 < points.rows; ++y) {
        for (int x = 0; x + 1 < points.cols; ++x) {
            const int i00 = vertexIndex.at<int>(y, x);
            const int i10 = vertexIndex.at<int>(y, x + 1);
            const int i01 = vertexIndex.at<int>(y + 1, x);
            const int i11 = vertexIndex.at<int>(y + 1, x + 1);

            const cv::Vec3f* p00 = i00 >= 0 ? &points.at<cv::Vec3f>(y, x) : nullptr;
            const cv::Vec3f* p10 = i10 >= 0 ? &points.at<cv::Vec3f>(y, x + 1) : nullptr;
            const cv::Vec3f* p01 = i01 >= 0 ? &points.at<cv::Vec3f>(y + 1, x) : nullptr;
            const cv::Vec3f* p11 = i11 >= 0 ? &points.at<cv::Vec3f>(y + 1, x + 1) : nullptr;

            if (p00 != nullptr && p10 != nullptr && p11 != nullptr &&
                triangleWithinThreshold(*p00, *p10, *p11, maxEdgeLength)) {
                faces.push_back({i00, i10, i11});
            }
            if (p00 != nullptr && p11 != nullptr && p01 != nullptr &&
                triangleWithinThreshold(*p00, *p11, *p01, maxEdgeLength)) {
                faces.push_back({i00, i11, i01});
            }
        }
    }

    file << "ply\nformat ascii 1.0\nelement vertex " << vertices.size()
         << "\nproperty float x\nproperty float y\nproperty float z\n"
         << "property uchar red\nproperty uchar green\nproperty uchar blue\n"
         << "element face " << faces.size()
         << "\nproperty list uchar int vertex_indices\nend_header\n";

    for (size_t i = 0; i < vertices.size(); ++i) {
        const cv::Vec3f& p = vertices[i];
        const cv::Vec3b& color = vertexColors[i];
        file << p[0] << " " << p[1] << " " << p[2] << " "
             << int(color[2]) << " " << int(color[1]) << " " << int(color[0]) << "\n";
    }
    for (const auto& face : faces) {
        file << "3 " << face[0] << " " << face[1] << " " << face[2] << "\n";
    }
    return true;
}

bool reconstructFromStripeData(const std::string& stripeDir,
                               const cv::Mat& cameraMatrixL, const cv::Mat& distCoeffsL,
                               const cv::Mat& cameraMatrixR, const cv::Mat& distCoeffsR,
                               const cv::Mat& R, const cv::Mat& T,
                               const cv::Size& imageSize,
                               const std::string& outputPlyPath) {
    StripeParams stripeParams;
    std::string imageDir;
    if (!loadStripeParams(stripeDir, stripeParams, imageDir)) {
        return false;
    }

    const size_t expectedImageCount = static_cast<size_t>(stripeParams.phaseShiftSteps) * stripeParams.periods.size();
    auto leftFiles = sortedImageFiles(imageDir, "L_", ".bmp");
    auto rightFiles = sortedImageFiles(imageDir, "R_", ".bmp");
    if (leftFiles.size() < expectedImageCount || rightFiles.size() < expectedImageCount) {
        std::cerr << "Stripe data must contain at least " << expectedImageCount
                  << " images for each side." << std::endl;
        return false;
    }

    std::vector<cv::Mat> leftImages(expectedImageCount), rightImages(expectedImageCount);
    for (size_t i = 0; i < expectedImageCount; ++i) {
        leftImages[i] = cv::imread(leftFiles[i], cv::IMREAD_GRAYSCALE);
        rightImages[i] = cv::imread(rightFiles[i], cv::IMREAD_GRAYSCALE);
        if (leftImages[i].empty() || rightImages[i].empty()) {
            std::cerr << "Failed to load stripe image: " << leftFiles[i] << " or " << rightFiles[i] << std::endl;
            return false;
        }
    }

    std::vector<cv::Mat> leftWrappedPhases;
    std::vector<cv::Mat> rightWrappedPhases;
    std::vector<cv::Mat> leftModulationMaps;
    std::vector<cv::Mat> rightModulationMaps;
    leftWrappedPhases.reserve(stripeParams.periods.size());
    rightWrappedPhases.reserve(stripeParams.periods.size());

    for (size_t g = 0; g < stripeParams.periods.size(); ++g) {
        size_t begin = g * stripeParams.phaseShiftSteps;
        size_t end = begin + stripeParams.phaseShiftSteps;
        std::vector<cv::Mat> leftGroup(leftImages.begin() + static_cast<long>(begin), leftImages.begin() + static_cast<long>(end));
        std::vector<cv::Mat> rightGroup(rightImages.begin() + static_cast<long>(begin), rightImages.begin() + static_cast<long>(end));

        cv::Mat leftModulation;
        cv::Mat rightModulation;
        leftWrappedPhases.push_back(computeWrappedPhaseNStep(leftGroup, &leftModulation));
        rightWrappedPhases.push_back(computeWrappedPhaseNStep(rightGroup, &rightModulation));
        leftModulationMaps.push_back(leftModulation);
        rightModulationMaps.push_back(rightModulation);
    }

    cv::Mat leftValidMask = computeValidMask(leftModulationMaps, stripeParams.minModulation);
    cv::Mat rightValidMask = computeValidMask(rightModulationMaps, stripeParams.minModulation);
    cv::Mat leftPhase = computeAbsolutePhase(leftWrappedPhases, stripeParams.periods, leftValidMask);
    cv::Mat rightPhase = computeAbsolutePhase(rightWrappedPhases, stripeParams.periods, rightValidMask);

    for (size_t g = 0; g < leftWrappedPhases.size(); ++g) {
        savePhaseDebugImage("left_wrapped_phase_group" + std::to_string(g + 1) + ".png",
                            leftWrappedPhases[g], leftValidMask);
        savePhaseDebugImage("right_wrapped_phase_group" + std::to_string(g + 1) + ".png",
                            rightWrappedPhases[g], rightValidMask);
    }
    savePhaseDebugImage("left_absolute_phase_raw.png", leftPhase, leftValidMask);
    savePhaseDebugImage("right_absolute_phase_raw.png", rightPhase, rightValidMask);

    cv::Mat leftRectifyMap1, leftRectifyMap2, rightRectifyMap1, rightRectifyMap2;
    cv::Mat R1, R2, P1, P2, Q;
    const cv::Size rectifiedSize = imageSize;

    cv::stereoRectify(cameraMatrixL, distCoeffsL,
                      cameraMatrixR, distCoeffsR,
                      imageSize, R, T,
                      R1, R2, P1, P2, Q,
                      0, -1, rectifiedSize);
        
    std::cout << "P1 = " << P1 << std::endl;
    std::cout << "P2 = " << P2 << std::endl;
    std::cout << "R1 = " << R1 << std::endl;
    std::cout << "R2 = " << R2 << std::endl;

    cv::initUndistortRectifyMap(cameraMatrixL, distCoeffsL, R1, P1, rectifiedSize, CV_32FC1,
                                leftRectifyMap1, leftRectifyMap2);
    cv::initUndistortRectifyMap(cameraMatrixR, distCoeffsR, R2, P2, rectifiedSize, CV_32FC1,
                                rightRectifyMap1, rightRectifyMap2);

    cv::Mat leftPhaseRect, rightPhaseRect;
    cv::remap(leftPhase, leftPhaseRect, leftRectifyMap1, leftRectifyMap2, cv::INTER_LINEAR,
              cv::BORDER_CONSTANT, cv::Scalar(std::numeric_limits<float>::quiet_NaN()));
    cv::remap(rightPhase, rightPhaseRect, rightRectifyMap1, rightRectifyMap2, cv::INTER_LINEAR,
              cv::BORDER_CONSTANT, cv::Scalar(std::numeric_limits<float>::quiet_NaN()));
    cv::Mat leftMaskRect, rightMaskRect;
    cv::remap(leftValidMask, leftMaskRect, leftRectifyMap1, leftRectifyMap2, cv::INTER_NEAREST);
    cv::remap(rightValidMask, rightMaskRect, rightRectifyMap1, rightRectifyMap2, cv::INTER_NEAREST);
    leftPhaseRect.setTo(std::numeric_limits<float>::quiet_NaN(), leftMaskRect == 0);
    rightPhaseRect.setTo(std::numeric_limits<float>::quiet_NaN(), rightMaskRect == 0);

    // 打印有效像素数（非 NaN 像素）
std::cout << "Left rect valid pixels: " 
          << cv::countNonZero(leftPhaseRect == leftPhaseRect) 
          << " / " << leftPhaseRect.total() << std::endl;
std::cout << "Right rect valid pixels: " 
          << cv::countNonZero(rightPhaseRect == rightPhaseRect) 
          << " / " << rightPhaseRect.total() << std::endl;

          // 计算有效区域的包围盒
cv::Mat leftMask = (leftPhaseRect == leftPhaseRect);
cv::Mat rightMask = (rightPhaseRect == rightPhaseRect);
cv::Rect leftROI = cv::boundingRect(leftMask);
cv::Rect rightROI = cv::boundingRect(rightMask);
std::cout << "Left valid ROI: " << leftROI << std::endl;
std::cout << "Right valid ROI: " << rightROI << std::endl;

    cv::Mat commonMask;
    cv::bitwise_and(leftMaskRect, rightMaskRect, commonMask);
    double commonMin = 0.0;
    double commonMax = 0.0;
    cv::Mat stackedFiniteMask = (leftPhaseRect == leftPhaseRect) & (rightPhaseRect == rightPhaseRect) & commonMask;
    if (cv::countNonZero(stackedFiniteMask) > 0) {
        double leftMin = 0.0, leftMax = 0.0, rightMin = 0.0, rightMax = 0.0;
        cv::minMaxLoc(leftPhaseRect, &leftMin, &leftMax, nullptr, nullptr, stackedFiniteMask);
        cv::minMaxLoc(rightPhaseRect, &rightMin, &rightMax, nullptr, nullptr, stackedFiniteMask);
        commonMin = std::min(leftMin, rightMin);
        commonMax = std::max(leftMax, rightMax);
    }

    savePhaseDebugImage("left_absolute_phase_rect.png", leftPhaseRect, leftMaskRect, commonMin, commonMax);
    savePhaseDebugImage("right_absolute_phase_rect.png", rightPhaseRect, rightMaskRect, commonMin, commonMax);

    cv::Mat disparityFloat;
    disparityFloat = cv::Mat(leftPhaseRect.size(), CV_32F, cv::Scalar(std::numeric_limits<float>::quiet_NaN()));
    const float phaseStep = static_cast<float>(kTwoPi / stripeParams.periods.front());
    const float monotonicTolerance = phaseStep * 0.35f;
    const float phaseTolerance = phaseStep * 1.25f;
    for (int y = 0; y < leftPhaseRect.rows; ++y) {
        std::vector<std::pair<float, int>> rightRowSamples;
        bool increasing = true;
        if (!buildMonotonicRowSamples(rightPhaseRect, rightMaskRect, y, monotonicTolerance,
                                      rightRowSamples, increasing)) continue;

        for (int x = 0; x < leftPhaseRect.cols; ++x) {
            if (leftMaskRect.at<uchar>(y, x) == 0) continue;
            float coord = leftPhaseRect.at<float>(y, x);
            if (!std::isfinite(coord)) continue;

            float matchedColumn = 0.0f;
            if (!interpolateMatchingColumn(rightRowSamples, coord, increasing, phaseTolerance,
                                           matchedColumn)) continue;
            disparityFloat.at<float>(y, x) = static_cast<float>(x) - matchedColumn;
        }
    }

    cv::Mat points;
    cv::reprojectImageTo3D(disparityFloat, points, Q, true);
    for (int y = 0; y < disparityFloat.rows; ++y) {
        for (int x = 0; x < disparityFloat.cols; ++x) {
            float disparity = disparityFloat.at<float>(y, x);
            if (!std::isfinite(disparity) || std::abs(disparity) < 1e-4f) {
                points.at<cv::Vec3f>(y, x) = cv::Vec3f(std::numeric_limits<float>::quiet_NaN(),
                                                       std::numeric_limits<float>::quiet_NaN(),
                                                       std::numeric_limits<float>::quiet_NaN());
            }
        }
    }

    for (int y = 0; y < points.rows; ++y) {
    for (int x = 0; x < points.cols; ++x) {
        cv::Vec3f& p = points.at<cv::Vec3f>(y, x);
        if (!isFinitePoint(p)) continue;
        p[1] = -p[1];   // Y 取反
        p[2] = -p[2];   // Z 取反
    }
}

    cv::Mat leftColor = cv::imread(leftFiles[0], cv::IMREAD_COLOR);
    if (leftColor.empty()) leftColor = cv::Mat(imageSize, CV_8UC3, cv::Scalar(255, 255, 255));
    cv::Mat rectifiedColor;
    cv::remap(leftColor, rectifiedColor, leftRectifyMap1, leftRectifyMap2, cv::INTER_LINEAR);

    bool saved = savePointCloudPLY(outputPlyPath, points, rectifiedColor);
    if (!saved) {
        std::cerr << "Failed to save PLY file." << std::endl;
        return false;
    }

    for (int y = 0; y < points.rows; ++y) {
    for (int x = 0; x < points.cols; ++x) {
        cv::Vec3f& p = points.at<cv::Vec3f>(y, x);
        if (!isFinitePoint(p)) continue;
        p[1] = -p[1];   // Y 取反
    }
}

    cv::Mat disparityDisplay;
    double dispMin, dispMax;
    cv::Mat disparityMask = disparityFloat == disparityFloat;
    cv::minMaxLoc(disparityFloat, &dispMin, &dispMax, nullptr, nullptr, disparityMask);
    if (dispMax > dispMin) {
        cv::Mat safeDisparity = disparityFloat.clone();
        safeDisparity.setTo(dispMin, ~disparityMask);
        safeDisparity.convertTo(disparityDisplay, CV_8U, 255.0 / (dispMax - dispMin), -dispMin * 255.0 / (dispMax - dispMin));
        disparityDisplay.setTo(0, ~disparityMask);
    } else {
        disparityFloat.convertTo(disparityDisplay, CV_8U);
    }

    cv::imwrite("left_unwrapped_phase.png", normalizePhaseForDisplay(leftPhaseRect));
    cv::imwrite("right_unwrapped_phase.png", normalizePhaseForDisplay(rightPhaseRect));
    cv::imwrite("disparity.png", disparityDisplay);

    std::cout << "Reconstruction saved to " << outputPlyPath << std::endl;
    return true;
}

} // namespace slr
