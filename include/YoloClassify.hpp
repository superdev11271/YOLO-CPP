#pragma once
#include "TrtInfer.hpp"
#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>

struct ClsResult {
    int   id;
    float conf;
};

class YoloClassify : public TrtInfer {
public:
    YoloClassify(const std::string& engine_path);
    ClsResult    predict(const cv::Mat& image);
    cv::Mat      plot(const cv::Mat& image, const ClsResult& result) const;

private:
    void        PreProcess(const cv::Mat& image, cv::Mat& out);
    ClsResult    PostProcess();

    std::vector<int> m_input_shape;
    std::vector<int> m_output_shape;
};
