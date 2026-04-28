#pragma once

#include <opencv2/opencv.hpp>
#include <map>
#include <string>
#include <vector>

namespace slr {

struct StripeParams {
    int phaseShiftSteps = 4;
    double minModulation = 0.0;
    std::vector<double> periods;
};

bool loadParameterFile(const std::string& path, std::map<std::string, double>& params);
std::vector<std::string> sortedImageFiles(const std::string& directory, const std::string& prefix, const std::string& suffix);
bool loadStripeParams(const std::string& stripeDir, StripeParams& params, std::string& imageDir);

bool detectChessboardCorners(const std::vector<cv::Mat>& images, cv::Size& boardSize,
                             std::vector<std::vector<cv::Point2f>>& imagePoints);

bool stereoCalibration(const std::string& calibDir, const cv::Size& boardSize,
                       cv::Size& imageSize,
                       cv::Mat& cameraMatrixL, cv::Mat& distCoeffsL,
                       cv::Mat& cameraMatrixR, cv::Mat& distCoeffsR,
                       cv::Mat& R, cv::Mat& T, cv::Mat& E, cv::Mat& F);

bool saveCalibration(const std::string& path,
                     const cv::Mat& cameraMatrixL, const cv::Mat& distCoeffsL,
                     const cv::Mat& cameraMatrixR, const cv::Mat& distCoeffsR,
                     const cv::Mat& R, const cv::Mat& T,
                     const cv::Mat& E, const cv::Mat& F,
                     const cv::Size& imageSize);

bool loadCalibration(const std::string& path,
                     cv::Mat& cameraMatrixL, cv::Mat& distCoeffsL,
                     cv::Mat& cameraMatrixR, cv::Mat& distCoeffsR,
                     cv::Mat& R, cv::Mat& T, cv::Mat& E, cv::Mat& F,
                     cv::Size& imageSize);

cv::Mat computeWrappedPhaseNStep(const std::vector<cv::Mat>& images, cv::Mat* modulation = nullptr);
cv::Mat computeAbsolutePhase(const std::vector<cv::Mat>& wrappedPhases,
                             const std::vector<double>& periods,
                             const cv::Mat& validMask);
cv::Mat normalizePhaseForDisplay(const cv::Mat& phase);
cv::Mat computeValidMask(const std::vector<cv::Mat>& modulationMaps, double minModulation);

bool reconstructFromStripeData(const std::string& stripeDir,
                               const cv::Mat& cameraMatrixL, const cv::Mat& distCoeffsL,
                               const cv::Mat& cameraMatrixR, const cv::Mat& distCoeffsR,
                               const cv::Mat& R, const cv::Mat& T,
                               const cv::Size& imageSize,
                               const std::string& outputPlyPath);

bool savePointCloudPLY(const std::string& path, const cv::Mat& points, const cv::Mat& colors);

} // namespace slr
