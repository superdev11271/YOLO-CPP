#pragma once

#include "TrtInfer.hpp"
#include <opencv2/opencv.hpp>
#include <vector>
#include <string>

inline const std::vector<std::string> CLASS_NAMES = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon",
    "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot",
    "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush"
};

struct SegObject {
    cv::Rect2f  box;
    cv::Mat     mask;
    int         class_id;
    float       conf;
};

class YoloSegment : public TrtInfer {
public:
    YoloSegment(const std::string& engine_path, float conf_threshold = 0.25f, float iou_threshold = 0.7f);
    cv::Mat                 preprocess(const cv::Mat& img);
    std::vector<SegObject>  postprocess();
    std::vector<SegObject>  predict(const cv::Mat& img);
    cv::Mat                 plot(const cv::Mat& img, const std::vector<SegObject>& results);

    int                     getInputH() const { return m_input_h; }
    int                     getInputW() const { return m_input_w; }

private:
    float                   m_conf_threshold;
    float                   m_iou_threshold;
    int                     m_input_h;
    int                     m_input_w;
    std::vector<int>        m_orig_shape;

    static cv::Mat          scaleMask(const cv::Mat& mask, int in_h, int in_w, int out_h, int out_w);
};
