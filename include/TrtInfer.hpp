
#pragma once
#include <cuda_runtime_api.h>
#include "NvInferPlugin.h"
#include <NvInfer.h>
#include <unordered_map>
#include <iostream>
#include <fstream>
#include <vector>
#include <chrono>

#define ENGINE_PROFILE 0
#define WARMUP_CNT 10

inline std::vector<int> dimsToVector(const nvinfer1::Dims& dims)
{
    std::vector<int> output(dims.nbDims);
    for (int i = 0; i < dims.nbDims; i++) {
        output[i] = dims.d[i];
    }
    return output;
}

inline nvinfer1::Dims vectorToDims(const std::vector<int> vector)
{
    nvinfer1::Dims dims;
    dims.nbDims = vector.size();
    for (int i = 0; i < dims.nbDims; i++) {
        dims.d[i] = vector[i];
    }
    return dims;
}

inline size_t get_size_by_dims(const nvinfer1::Dims& dims)
{
    size_t size = 1;
    for (int i = 0; i < dims.nbDims; i++) {
        size *= dims.d[i];
    }
    return size;
}

inline bool isDynamic(const nvinfer1::Dims dims)
{
    for (int i = 0; i < dims.nbDims; ++i)
        if (dims.d[i] == -1)
            return true;
    return false;
}

inline bool isDimsInRange(const nvinfer1::Dims& dims,  const nvinfer1::Dims& minDims, const nvinfer1::Dims& maxDims)
{
    if (dims.nbDims != minDims.nbDims || dims.nbDims != maxDims.nbDims)
    {
        return false;
    }
    for (int i = 0; i < dims.nbDims; ++i)
    {
        if (dims.d[i] < minDims.d[i] || dims.d[i] > maxDims.d[i])
        {
            return false;
        }
    }
    return true;
}

inline void printDims(const nvinfer1::Dims& d)
{
    for (int i = 0; i < d.nbDims; ++i)
        std::cout << d.d[i] << " ";
}

inline size_t type_to_size(const nvinfer1::DataType& type) {
    switch (type) {
        case nvinfer1::DataType::kFLOAT:  return 4;
        case nvinfer1::DataType::kHALF:   return 2;
        case nvinfer1::DataType::kINT8:   return 1;
        case nvinfer1::DataType::kINT32:  return 4;
        case nvinfer1::DataType::kBOOL:   return 1;
        case nvinfer1::DataType::kUINT8:  return 1;
        case nvinfer1::DataType::kFP8:    return 1;
        default: throw std::runtime_error("There is Unknown DataType");
    }
}

class Logger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) { //kINTERNAL_ERROR ,kERROR ,kWARNING ,kINFO ,kVERBOSE 
            std::cout << "[TensorRT] " << msg << std::endl;
        }
    }
};

class TrtInfer
{
private:
    nvinfer1::ICudaEngine*      engine  = nullptr;
    nvinfer1::IRuntime*         runtime = nullptr;
    nvinfer1::IExecutionContext*context = nullptr;
    cudaStream_t                stream  = nullptr;
    Logger                      gLogger;

    std::vector<std::string>    input_names;
    std::vector<std::string>    output_names;
    std::vector<void*>          input_cuda_ptrs;
    std::vector<void*>          output_cuda_ptrs;
    std::vector<void*>          output_host_ptrs;
    std::vector<size_t>         input_type_bytes;
    std::vector<size_t>         output_type_bytes;
    std::unordered_map<std::string, int> nameToIndex;


public:
    TrtInfer(const std::string engine_path);
    ~TrtInfer();
    std::string                 getInputName(int index) const;
    std::string                 getOutputName(int index) const;
    std::vector<int>            getInputShape(int index) const;
    std::vector<int>            getInputShape(const std::string name) const;
    std::vector<int>            getOutputShape(int index) const;
    std::vector<int>            getOutputShape(const std::string name) const;
    bool                        setInputShape(int index, const std::vector<int> shape);
    bool                        setInputShape(const std::string name, const std::vector<int> shape);
    bool                        setInputData(int index, void* data, size_t size);
    bool                        setInputData(const std::string name, void* data, size_t size);
    void*                       getOutputData(int index);
    void*                       getOutputData(const std::string name);
    bool                        infer();
    bool                        warmup();
    void                        showModelSummary();
    void                        showInferTime(int cnt = 50);
};