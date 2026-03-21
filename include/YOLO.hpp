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

struct SegObject {
    int         id;
    float       conf;
    cv::Rect    box;
    cv::Mat     mask;
};

struct ClsResult {
    int   id;
    float conf;
};

class YOLO : public TrtInfer {
public:
    YOLO(const std::string& engine_path, float conf_thres = 0.25f, float iou_thres = 0.45f);
    std::vector<DetObject> detect(const cv::Mat& image);
    std::vector<SegObject> segment(const cv::Mat& image);
    ClsResult              classify(const cv::Mat& image);
    cv::Mat                plot(const cv::Mat& image, const std::vector<DetObject>& results) const;
    cv::Mat                plot(const cv::Mat& img, const std::vector<SegObject>& results) const;
    cv::Mat                plot(const cv::Mat& image, const ClsResult& result) const;

private:
    void                   PreProcess(const cv::Mat& img, cv::Mat& out);
    void                   PreProcessCls(const cv::Mat& img, cv::Mat& out);
    void                   PostProcess(std::vector<DetObject>& results);
    void                   PostProcess(std::vector<SegObject>& results);
    void                   PostProcess(ClsResult& result);
    void                   scaleMask(const cv::Mat& mask, cv::Mat& out, int in_h, int in_w, int out_h, int out_w);

    float                  m_conf_threshold;
    float                  m_iou_threshold;
    std::vector<int>       m_input_shape;
    std::vector<int>       m_output_shape;
    std::vector<int>       m_orig_shape;
};
