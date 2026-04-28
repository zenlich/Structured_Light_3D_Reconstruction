#include "structured_light.h"
#include <iostream>

void printUsage() {
    std::cout << "Usage:\n"
              << "  reconstruct_app calibrate <calib_dir> <output.yml> [board_width board_height]\n"
              << "  reconstruct_app phase <stripe_dir> <side(L|R)> <output.png>\n"
              << "  reconstruct_app reconstruct <stripe_dir> <calib.yml> <output.ply>\n";
}

int main(int argc, char* argv[]) {
    if (argc < 2) {
        printUsage();
        return 1;
    }

    std::string command = argv[1];
    if (command == "calibrate") {
        if (argc < 4) {
            printUsage();
            return 1;
        }
        std::string calibDir = argv[2];
        std::string outputFile = argv[3];
        cv::Size boardSize(7, 5);
        if (argc >= 6) {
            boardSize.width = std::stoi(argv[4]);
            boardSize.height = std::stoi(argv[5]);
        }

        cv::Mat cameraMatrixL, distCoeffsL, cameraMatrixR, distCoeffsR, R, T, E, F;
        cv::Size imageSize;
        if (!slr::stereoCalibration(calibDir, boardSize, imageSize,
                                     cameraMatrixL, distCoeffsL,
                                     cameraMatrixR, distCoeffsR,
                                     R, T, E, F)) {
            return 1;
        }
        if (!slr::saveCalibration(outputFile,
                                  cameraMatrixL, distCoeffsL,
                                  cameraMatrixR, distCoeffsR,
                                  R, T, E, F, imageSize)) {
            std::cerr << "Failed to save calibration to " << outputFile << std::endl;
            return 1;
        }
        std::cout << "Calibration saved to " << outputFile << std::endl;
        return 0;
    }

    if (command == "phase") {
        if (argc != 5) {
            printUsage();
            return 1;
        }
        std::string stripeDir = argv[2];
        std::string side = argv[3];
        std::string outputPath = argv[4];

        slr::StripeParams stripeParams;
        std::string imageDir;
        if (!slr::loadStripeParams(stripeDir, stripeParams, imageDir)) {
            return 1;
        }

        std::string prefix = (side == "L" ? "L_" : "R_");
        const size_t expectedImageCount = static_cast<size_t>(stripeParams.phaseShiftSteps) * stripeParams.periods.size();
        auto files = slr::sortedImageFiles(imageDir, prefix, ".bmp");
        if (files.size() < expectedImageCount) {
            std::cerr << "Need at least " << expectedImageCount << " stripe images for side "
                      << side << "." << std::endl;
            return 1;
        }

        std::vector<cv::Mat> images(expectedImageCount);
        for (size_t i = 0; i < expectedImageCount; ++i) {
            images[i] = cv::imread(files[i], cv::IMREAD_GRAYSCALE);
            if (images[i].empty()) {
                std::cerr << "Failed to load " << files[i] << std::endl;
                return 1;
            }
        }

        std::vector<cv::Mat> wrappedPhases;
        std::vector<cv::Mat> modulationMaps;
        wrappedPhases.reserve(stripeParams.periods.size());
        modulationMaps.reserve(stripeParams.periods.size());
        for (size_t g = 0; g < stripeParams.periods.size(); ++g) {
            size_t begin = g * stripeParams.phaseShiftSteps;
            size_t end = begin + stripeParams.phaseShiftSteps;
            std::vector<cv::Mat> group(images.begin() + static_cast<long>(begin), images.begin() + static_cast<long>(end));
            cv::Mat modulation;
            wrappedPhases.push_back(slr::computeWrappedPhaseNStep(group, &modulation));
            modulationMaps.push_back(modulation);
        }

        cv::Mat validMask = slr::computeValidMask(modulationMaps, stripeParams.minModulation);
        cv::Mat phase = slr::computeAbsolutePhase(wrappedPhases, stripeParams.periods, validMask);

        cv::Mat display = slr::normalizePhaseForDisplay(phase);
        if (!cv::imwrite(outputPath, display)) {
            std::cerr << "Failed to write " << outputPath << std::endl;
            return 1;
        }
        std::cout << "Phase map saved to " << outputPath << std::endl;
        return 0;
    }

    if (command == "reconstruct") {
        if (argc != 5) {
            printUsage();
            return 1;
        }
        std::string stripeDir = argv[2];
        std::string calibFile = argv[3];
        std::string outputPly = argv[4];

        cv::Mat cameraMatrixL, distCoeffsL, cameraMatrixR, distCoeffsR, R, T, E, F;
        cv::Size imageSize;
        if (!slr::loadCalibration(calibFile, cameraMatrixL, distCoeffsL,
                                  cameraMatrixR, distCoeffsR,
                                  R, T, E, F, imageSize)) {
            std::cerr << "Failed to load calibration from " << calibFile << std::endl;
            return 1;
        }

        if (!slr::reconstructFromStripeData(stripeDir, cameraMatrixL, distCoeffsL,
                                            cameraMatrixR, distCoeffsR,
                                            R, T, imageSize,
                                            outputPly)) {
            return 1;
        }
        return 0;
    }

    printUsage();
    return 1;
}
