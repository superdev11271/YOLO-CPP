#pragma once
#include "TrtInfer.hpp"
#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <vector>
#include <string>

struct DetObject {
    cv::Rect2f  box;
    int         class_id;
    float       conf;
};

class YoloDetect : public TrtInfer {
public:
    YoloDetect(const std::string& engine_path, float conf_thres = 0.25f, float iou_thres = 0.45f);
    std::vector<DetObject>  predict(const cv::Mat& image);
    cv::Mat                 plot(const cv::Mat& image, const std::vector<DetObject>& detections) const;

private:
    cv::Mat                 preprocess(const cv::Mat& image);
    std::vector<DetObject>  postprocess();

    float               conf_thres;
    float               iou_thres;
    int                 input_height;
    int                 input_width;
    int                 img_height;
    int                 img_width;
    int                 pad_left;
    int                 pad_top;
    static constexpr const char* CLASS_NAMES[80] = {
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
        "hair drier", "toothbrush",
    };
};
