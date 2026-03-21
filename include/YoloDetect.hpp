#pragma once
#include "TrtInfer.hpp"
#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <vector>
#include <string>

struct DetObject {
    int         id;
    float       conf;
    cv::Rect  box;
};

class YoloDetect : public TrtInfer {
public:
    YoloDetect(const std::string& engine_path, float conf_thres = 0.25f, float iou_thres = 0.45f);
    std::vector<DetObject> predict(const cv::Mat& image);
    cv::Mat                plot(const cv::Mat& image, const std::vector<DetObject>& detections) const;

private:
    void                   PreProcess(const cv::Mat& img, cv::Mat& out);
    void                   PostProcess(std::vector<DetObject>& results);

    float                  m_conf_threshold;
    float                  m_iou_threshold;
    std::vector<int>       m_input_shape;
    std::vector<int>       m_output_shape;
    std::vector<int>       m_orig_shape;
};
