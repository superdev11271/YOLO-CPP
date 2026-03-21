#pragma once

#include "TrtInfer.hpp"
#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <string>
#include <vector>

struct SegObject {
    int         id;
    float       conf;
    cv::Rect    box;
    cv::Mat     mask;
};

class YoloSegment : public TrtInfer {
public:
    YoloSegment(const std::string& engine_path, float conf_threshold = 0.25f, float iou_threshold = 0.7f);
    std::vector<SegObject> predict(const cv::Mat& img);
    cv::Mat                plot(const cv::Mat& img, const std::vector<SegObject>& results) const;

private:
    void                   PreProcess(const cv::Mat& img, cv::Mat& out);
    void                   PostProcess(std::vector<SegObject>& results);
    void                   scaleMask(const cv::Mat& mask, cv::Mat& out, int in_h, int in_w, int out_h, int out_w);

    float                  m_conf_threshold;
    float                  m_iou_threshold;
    std::vector<int>       m_input_shape;
    std::vector<int>       m_output_shape;
    std::vector<int>       m_orig_shape;

};
