#include "YOLO.hpp"
#include <iostream>
#include <exception>

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <engine.engine> <image_path>\n", argv[0]);
        return -1;
    }
    const std::string engine_path = argv[1];
    const std::string image_path = argv[2];

    try {
        YOLO yolo(engine_path, 0.25f, 0.7f);
        cv::Mat img = cv::imread(image_path);
        if (img.empty()) {
            std::cerr << "Cannot read image: " << image_path << std::endl;
            return 1;
        }
        auto results = yolo.detect(img);
        cv::Mat annotated = yolo.plot(img, results);
        cv::imshow("YOLO Detection (TensorRT)", annotated);
        cv::waitKey(0);
        cv::destroyAllWindows();
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
