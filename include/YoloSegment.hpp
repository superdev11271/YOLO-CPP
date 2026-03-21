#pragma once

#include "TrtInfer.hpp"
#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <algorithm>
#include <cstring>
#include <string>
#include <vector>
#include <cstdio>
#include <cmath>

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
    int         id;
    float       conf;
    cv::Rect    box;
    cv::Mat     mask;
};

class YoloSegment : public TrtInfer {
public:
    YoloSegment(const std::string& engine_path, float conf_threshold = 0.25f, float iou_threshold = 0.7f);
    std::vector<SegObject>  predict(const cv::Mat& img);
    cv::Mat                 plot(const cv::Mat& img, const std::vector<SegObject>& results);

private:
    void                    PreProcess(const cv::Mat& img, cv::Mat& out);
    void                    PostProcess(std::vector<SegObject>& results);
    void                    scaleMask(const cv::Mat& mask, cv::Mat& out, int in_h, int in_w, int out_h, int out_w);

private:
    float                   m_conf_threshold;
    float                   m_iou_threshold;
    std::vector<int>        m_input_shape;
    std::vector<int>        m_output_shape;
    std::vector<int>        m_orig_shape;

};
