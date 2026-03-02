#pragma once
#include "TrtInfer.hpp"
#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>

struct ClsResult {
    int   class_id;
    float score;
};

class YoloClassify : public TrtInfer {
public:
    explicit     YoloClassify(const std::string& engine_path);
    ClsResult    predict(const cv::Mat& image);
    cv::Mat      plot(const cv::Mat& image, const ClsResult& result) const;

private:
    cv::Mat      preprocess(const cv::Mat& image);
    ClsResult    postprocess();

    int          input_size;
};
