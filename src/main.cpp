#include "YoloClassify.hpp"
#include <iostream>
#include <exception>

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: ./YoloClassify [model_trt.engine] [image path]\n");
        return -1;
    }
    const std::string engine_path = argv[1];
    const std::string image_path  = argv[2];

    try {
        YoloClassify classifier(engine_path);

        cv::Mat img = cv::imread(image_path);
        if (img.empty()) {
            std::cerr << "Cannot read image: " << image_path << std::endl;
            return 1;
        }

        ClsResult result = classifier.predict(img);
        std::cout << "class: " << result.class_id << "  score: " << result.score << std::endl;
        cv::Mat annotated = classifier.plot(img, result);
        cv::imshow("YOLO Classification (TensorRT)", annotated);
        cv::waitKey(0);
        cv::destroyAllWindows();
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
