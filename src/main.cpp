#include "YoloDetect.hpp"
#include <iostream>
#include <exception>

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr,"Usage: ./YoloDetect [model_trt.engine] [image or video path] \n");
        return -1;
    }
    const std::string engine_path = argv[1];
    const std::string image_path = argv[2];

    try {
        YoloDetect detector(engine_path, 0.25f, 0.45f);

        cv::Mat img = cv::imread(image_path);
        if (img.empty()) {
            std::cerr << "Cannot read image: " << image_path << std::endl;
            return 1;
        }

        std::vector<DetObject> detections = detector.predict(img);
        std::cout << "Detected " << detections.size() << " objects" << std::endl;
        cv::Mat annotated = detector.plot(img, detections);
        cv::imshow("YOLO Detection (TensorRT)", annotated);
        cv::waitKey(0);
        cv::destroyAllWindows();
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
