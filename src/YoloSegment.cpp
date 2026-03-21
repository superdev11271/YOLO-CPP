#include "YoloSegment.hpp"


YoloSegment::YoloSegment(const std::string& engine_path, float conf_threshold, float iou_threshold)
    : TrtInfer(engine_path)
    , m_conf_threshold(conf_threshold)
    , m_iou_threshold(iou_threshold)
{
    m_input_shape =     getInputShape(0);
}
//----------------------------------------------------------------------------------------
void YoloSegment::PreProcess(const cv::Mat& img, cv::Mat& out)
{
    int h =         img.rows;
    int w =         img.cols;
    m_orig_shape =  {h, w};
    int input_h =   m_input_shape[2];
    int input_w =   m_input_shape[2];
    float r =       std::min(static_cast<float>(input_h) / h, static_cast<float>(input_w) / w);
    int new_w =     static_cast<int>(std::round(w * r));
    int new_h =     static_cast<int>(std::round(h * r));
    float dw =      (input_w - new_w) / 2.f;
    float dh =      (input_h - new_h) / 2.f;

    cv::resize(img, out, cv::Size(new_w, new_h), 0, 0, cv::INTER_LINEAR);

    int top =       static_cast<int>(std::round(dh - 0.1f));
    int bottom =    static_cast<int>(std::round(dh + 0.1f));
    int left =      static_cast<int>(std::round(dw - 0.1f));
    int right =     static_cast<int>(std::round(dw + 0.1f));

    cv::copyMakeBorder(out, out, top, bottom, left, right, cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));
    cv::dnn::blobFromImage(out, out, 1.0 / 255.0, cv::Size(input_w, input_h), cv::Scalar(), true, false, CV_32F);

    return;
}
//----------------------------------------------------------------------------------------
void YoloSegment::scaleMask(const cv::Mat& mask, cv::Mat& out, int in_h, int in_w, int out_h, int out_w)
{
    float gain  =   std::min(static_cast<float>(in_h) / out_h, static_cast<float>(in_w) / out_w);
    float pad_x =   (in_w - out_w * gain) / 2.f;
    float pad_y =   (in_h - out_h * gain) / 2.f;
    int px      =   static_cast<int>(pad_x);
    int py      =   static_cast<int>(pad_y);
    int crop_w  =   mask.cols - 2 * px;
    int crop_h  =   mask.rows - 2 * py;
    if (crop_w <= 0 || crop_h <= 0) return;
    cv::Mat         cropped = mask(cv::Rect(px, py, crop_w, crop_h)).clone();
    cv::resize(cropped, out, cv::Size(out_w, out_h), 0, 0, cv::INTER_LINEAR);
    return;
}
//----------------------------------------------------------------------------------------
void YoloSegment::PostProcess(std::vector<SegObject>& results)
{
    int out_h =         m_orig_shape[0];
    int out_w =         m_orig_shape[1];
    int input_h =       m_input_shape[2];
    int input_w =       m_input_shape[2];

    float* output0 =    static_cast<float*>(getOutputData(0));
    float* output1 =    static_cast<float*>(getOutputData(1));

    std::vector<int>    out0_shape = getOutputShape(0);
    std::vector<int>    out1_shape = getOutputShape(1);
    int pred_cols =     out0_shape[1];
    int num_boxes =     out0_shape[2];

    int mask_dim =      out1_shape[1];
    int mh =            out1_shape[2];
    int mw =            out1_shape[3];
    int class_num =     pred_cols - 4 - mask_dim;

    std::vector<cv::Rect2d> bboxes;
    std::vector<float>      scores_list;
    std::vector<int>        class_ids_list;
    std::vector<cv::Mat>    mask_coeffs_list;

    for (int i = 0; i < num_boxes; ++i) {
        int max_cls = 0;
        float max_score = output0[4 * num_boxes + i];
        for (int k = 1; k < class_num; ++k) {
            float s = output0[(4 + k) * num_boxes + i];
            if (s > max_score) {
                max_score = s;
                max_cls =   k;
            }
        }
        if (max_score <= m_conf_threshold) continue;
        float cx = output0[0 * num_boxes + i], cy = output0[1 * num_boxes + i];
        float w = output0[2 * num_boxes + i], h = output0[3 * num_boxes + i];
        bboxes.push_back(cv::Rect2d(cx - w * 0.5, cy - h * 0.5, w, h));
        scores_list.push_back(max_score);
        class_ids_list.push_back(max_cls);
        cv::Mat mask_coeffs(1, mask_dim, CV_32F);
        for (int d = 0; d < mask_dim; ++d)
            mask_coeffs.at<float>(0, d) = output0[(4 + class_num + d) * num_boxes + i];
        mask_coeffs_list.push_back(mask_coeffs.clone());
    }

    if (bboxes.empty())
        return;

    std::vector<int> indices;
    cv::dnn::NMSBoxes(bboxes, scores_list, m_conf_threshold, m_iou_threshold, indices);

    float* mask_output = static_cast<float*>(getOutputData(1));
    cv::Mat protos(mask_dim, mh * mw, CV_32F, mask_output);  // [mask_dim, mh*mw], wraps output buffer

    float gain  = std::min(static_cast<float>(input_h) / out_h, static_cast<float>(input_w) / out_w);
    float pad_x = (input_w - out_w * gain) / 2.f;
    float pad_y = (input_h - out_h * gain) / 2.f;

    for (int idx : indices) {
        const cv::Rect2d& r = bboxes[idx];
        cv::Rect2f box(static_cast<float>(r.x), static_cast<float>(r.y),
                      static_cast<float>(r.width), static_cast<float>(r.height));

        cv::Mat coeff       = mask_coeffs_list[idx];                   // [1, mask_dim]
        cv::Mat matmul_res  = coeff * protos;                     // [1, mh*mw]
        cv::Mat mask_mat    = matmul_res.reshape(1, mh);            // [mh, mw]
        int x = std::max(0, static_cast<int>(box.x * mw / input_w));
        int y = std::max(0, static_cast<int>(box.y * mh / input_h));
        int w = std::min(static_cast<int>(box.width * mw / input_w), mw - x);
        int h = std::min(static_cast<int>(box.height * mh / input_h), mh - y);
        cv::Mat mask_cropped;
        if (w > 0 && h > 0) {
            cv::Rect safe_roi(x, y, w, h);
            cv::Mat cropped = mask_mat(safe_roi);
            mask_cropped = cv::Mat::zeros(mh, mw, CV_32F);
            cropped.copyTo(mask_cropped(safe_roi));
        } else {
            mask_cropped = cv::Mat::zeros(mh, mw, CV_32F);
        }
        cv::Mat mask_input_size;
        cv::resize(mask_cropped, mask_input_size, cv::Size(input_w, input_h), 0, 0, cv::INTER_LINEAR);
        cv::Mat mask_final;
        scaleMask(mask_input_size, mask_final, input_h, input_w, out_h, out_w);

        float x1 = (box.x - pad_x) / gain;
        float y1 = (box.y - pad_y) / gain;
        float x2 = (box.x + box.width - pad_x) / gain;
        float y2 = (box.y + box.height - pad_y) / gain;
        x1 = std::max(0.f, std::min(static_cast<float>(out_w), x1));
        y1 = std::max(0.f, std::min(static_cast<float>(out_h), y1));
        x2 = std::max(0.f, std::min(static_cast<float>(out_w), x2));
        y2 = std::max(0.f, std::min(static_cast<float>(out_h), y2));
        box.x = x1;
        box.y = y1;
        box.width = x2 - x1;
        box.height = y2 - y1;

        SegObject obj;
        obj.box = cv::Rect(
            static_cast<int>(std::lround(box.x)),
            static_cast<int>(std::lround(box.y)),
            std::max(0, static_cast<int>(std::lround(box.width))),
            std::max(0, static_cast<int>(std::lround(box.height))));
        obj.mask = (mask_final > 0);
        obj.id = class_ids_list[idx];
        obj.conf = scores_list[idx];
        results.push_back(obj);
    }
    return;
}
//----------------------------------------------------------------------------------------
std::vector<SegObject> YoloSegment::predict(const cv::Mat& img)
{
    std::vector<SegObject> out;
    cv::Mat blob;
    PreProcess(img, blob);
    const size_t input_size = blob.total() * blob.elemSize();
    if (!setInputData(0, blob.ptr<float>(), input_size))
        return out;
    if (!infer())
        return out;
    PostProcess(out);
    return out;
}
//----------------------------------------------------------------------------------------
cv::Mat YoloSegment::plot(const cv::Mat& img, const std::vector<SegObject>& results)
{
    cv::Mat out = img.clone();
    cv::Scalar colors[] = {
        cv::Scalar(56, 189, 255), cv::Scalar(255, 56, 96), cv::Scalar(56, 255, 204), cv::Scalar(255, 204, 56),
        cv::Scalar(204, 56, 255), cv::Scalar(56, 96, 255), cv::Scalar(255, 56, 204), cv::Scalar(96, 255, 56)
    };
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        if (!r.mask.empty() && r.mask.rows == out.rows && r.mask.cols == out.cols) {
            cv::Mat colored(out.size(), CV_8UC3, cv::Scalar(0, 0, 0));
            cv::Scalar c = colors[i % 8];
            colored.setTo(c, r.mask);
            cv::addWeighted(colored, 0.6f, out, 1.f, 0, out);
        }
    }
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        int x1 = r.box.x;
        int y1 = r.box.y;
        int x2 = r.box.x + r.box.width;
        int y2 = r.box.y + r.box.height;
        std::string name = (r.id >= 0 && r.id < static_cast<int>(CLASS_NAMES.size()))
                           ? CLASS_NAMES[r.id] : std::to_string(r.id);
        char buf[64];
        snprintf(buf, sizeof(buf), "%.2f", r.conf);
        std::string label = name + " " + buf;
        cv::rectangle(out, cv::Point(x1, y1), cv::Point(x2, y2), cv::Scalar(0, 255, 0), 2);
        int baseline = 0;
        cv::Size ts = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseline);
        int label_y0 = std::max(0, y1 - ts.height - 4);
        cv::rectangle(out, cv::Point(x1, label_y0), cv::Point(x1 + ts.width + 4, y1), cv::Scalar(0, 255, 0), -1);
        cv::putText(out, label, cv::Point(x1 + 2, y1 - 6), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 0), 1);
    }
    return out;
}
//----------------------------------------------------------------------------------------