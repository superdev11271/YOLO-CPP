#include "TrtInfer.hpp"

TrtInfer::TrtInfer(const std::string engine_path)
{
    std::ifstream file(engine_path, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open engine file: " + engine_path);
    }
    file.seekg(0, std::ios::end);
    auto size = file.tellg();
    file.seekg(0, std::ios::beg);
    char* trtModelStream = new char[size];
    file.read(trtModelStream, size);
    file.close();

    initLibNvInferPlugins(&this->gLogger, "");
    this->runtime = nvinfer1::createInferRuntime(this->gLogger);
    this->engine = this->runtime->deserializeCudaEngine(trtModelStream, size);
     if (!this->engine) {
        throw std::runtime_error("Failed to deserialize CUDA engine");
    }
    delete[] trtModelStream;

    this->context = this->engine->createExecutionContext();

    cudaStreamCreate(&this->stream);

    for (int i = 0; i < this->engine->getNbIOTensors(); ++ i) {
        std::string tensorName = this->engine->getIOTensorName(i);
        nvinfer1::TensorIOMode tensorType = this->engine->getTensorIOMode(tensorName.data());
        nvinfer1::DataType tensorDatatype = this->engine->getTensorDataType(tensorName.data());
        size_t type_byte = type_to_size(tensorDatatype);
        if (tensorType == nvinfer1::TensorIOMode::kINPUT) {
            this->input_names.push_back(tensorName);
            this->nameToIndex[tensorName] = this->input_names.size();
            this->input_type_bytes.push_back(type_byte);
        } else if(tensorType == nvinfer1::TensorIOMode::kOUTPUT){
            this->output_names.push_back(tensorName);
            this->nameToIndex[tensorName] = this->output_names.size();
            this->output_type_bytes.push_back(type_byte);
        }
    }

    for (int i = 0; i < this->input_names.size(); i++){
        nvinfer1::Dims tensorShape = this->engine->getTensorShape(this->input_names[i].data());
        if(isDynamic(tensorShape)){
            tensorShape = engine->getProfileShape(this->input_names[i].data(), ENGINE_PROFILE, nvinfer1::OptProfileSelector::kMAX);
        }
        void* d_ptr;
        size_t size = get_size_by_dims(tensorShape) * this->input_type_bytes[i];
        cudaError_t err = cudaMallocAsync(&d_ptr, size, this->stream);
        if (err != cudaSuccess) {
            throw std::runtime_error(std::string("cudaMallocAsync failed: ") + cudaGetErrorString(err));
        }
        this->context->setInputShape(this->input_names[i].data(), tensorShape);
        this->context->setInputTensorAddress(this->input_names[i].data(), d_ptr);
        this->input_cuda_ptrs.push_back(d_ptr);
    }
    
    for (int i = 0; i < this->output_names.size(); i++){
        nvinfer1::Dims tensorShape = this->context->getTensorShape(this->output_names[i].data());
        void* d_ptr;
        size_t size = get_size_by_dims(tensorShape) * this->output_type_bytes[i];
        cudaError_t err = cudaMallocAsync(&d_ptr, size, this->stream);
        if (err != cudaSuccess) {
            throw std::runtime_error(std::string("cudaMallocAsync failed: ") + cudaGetErrorString(err));
        }
        void *h_ptr;
        err = cudaHostAlloc(&h_ptr, size, 0);
        if (err != cudaSuccess) {
            throw std::runtime_error(std::string("cudaHostAlloc failed: ") + cudaGetErrorString(err));
        }
        this->context->setOutputTensorAddress(this->output_names[i].data(), d_ptr);
        this->output_cuda_ptrs.push_back(d_ptr);
        this->output_host_ptrs.push_back(h_ptr);
    }
}
//----------------------------------------------------------------------------------------
TrtInfer::~TrtInfer()
{
    delete this->context;
	delete this->engine;
	delete this->runtime;
    
    cudaStreamDestroy(this->stream);
    
    for (auto& ptr : this->input_cuda_ptrs) {
        cudaFree(ptr);
    }
    for (auto& ptr : this->output_cuda_ptrs) {
        cudaFree(ptr);
    }
    
    for (auto& ptr : this->output_host_ptrs) {
        cudaFreeHost(ptr);
    }
}
//----------------------------------------------------------------------------------------
std::string TrtInfer::getInputName(int index) const
{
    return this->input_names[index];
}
//----------------------------------------------------------------------------------------
std::string TrtInfer::getOutputName(int index) const
{
    return this->output_names[index];
}
//----------------------------------------------------------------------------------------
std::vector<int> TrtInfer::getInputShape(int index) const
{
    return this->getInputShape(this->input_names[index]);
}
//----------------------------------------------------------------------------------------
std::vector<int> TrtInfer::getInputShape(const std::string name) const
{
    nvinfer1::Dims dims = this->context->getTensorShape(name.data());
    return dimsToVector(dims);
}
//----------------------------------------------------------------------------------------
std::vector<int> TrtInfer::getOutputShape(int index) const
{
    return this->getOutputShape(this->output_names[index]);
}
//----------------------------------------------------------------------------------------
std::vector<int> TrtInfer::getOutputShape(const std::string name) const
{
    nvinfer1::Dims dims = this->context->getTensorShape(name.data());
    return dimsToVector(dims);
}
//----------------------------------------------------------------------------------------
bool TrtInfer::setInputData(int index, void* data, size_t size)
{
    nvinfer1::Dims dims = this->context->getTensorShape(this->input_names[index].data());
    size_t requiredSize = get_size_by_dims(dims) * this->input_type_bytes[index];
    if(size != requiredSize){
        std::cout << "Input size mismatch!" << std::endl;
    }
    cudaError_t err = cudaMemcpyAsync(this->input_cuda_ptrs[index], data, size, cudaMemcpyHostToDevice, this->stream);
    if (err != cudaSuccess)
    {        
        std::cerr << "CUDA memcpy failed: "<< cudaGetErrorString(err) << std::endl;
        return false;
    }
    return true;
}
//----------------------------------------------------------------------------------------
bool TrtInfer::setInputShape(int index, const std::vector<int> shape)
{
    return this->setInputShape(this->input_names[index], shape);
}
//----------------------------------------------------------------------------------------
bool TrtInfer::setInputShape(const std::string name, const std::vector<int> shape)
{
    nvinfer1::Dims dims = vectorToDims(shape);
    if(!this->context->setInputShape(name.data(), dims)){
        std::cerr << "Invalid input shape!" << std::endl;
        return false;
    }
    return true;
}
//----------------------------------------------------------------------------------------
bool TrtInfer::setInputData(const std::string name, void* data, size_t size)
{
    return this->setInputData(this->nameToIndex.at(name), data, size);
}
//----------------------------------------------------------------------------------------
void* TrtInfer::getOutputData(int index)
{
    return this->output_host_ptrs[index];
}
//----------------------------------------------------------------------------------------
void* TrtInfer::getOutputData(const std::string name)
{
    return this->output_host_ptrs[this->nameToIndex.at(name)];
}
//----------------------------------------------------------------------------------------
bool TrtInfer::infer()
{
    this->context->enqueueV3(this->stream);
    for (int i = 0; i < this->output_names.size(); i++) {
        nvinfer1::Dims dims = this->context->getTensorShape(this->output_names[i].data());
        size_t osize = get_size_by_dims(dims) * this->output_type_bytes[i];
        cudaError_t err = cudaMemcpyAsync(this->output_host_ptrs[i], this->output_cuda_ptrs[i], osize, cudaMemcpyDeviceToHost, this->stream);
        if (err != cudaSuccess)
        {
            std::cerr << "CUDA memcpy failed: "<< cudaGetErrorString(err) << std::endl;
            return false;
        }
    }
    cudaStreamSynchronize(this->stream);
    return true;
}
//----------------------------------------------------------------------------------------
bool TrtInfer::warmup()
{
    for (int cnt = 0; cnt < WARMUP_CNT; cnt++) {
        for (int i = 0; i < this->input_names.size(); i++) {
            nvinfer1::Dims dims = this->context->getTensorShape(this->input_names[i].data());
            size_t size = get_size_by_dims(dims) * this->input_type_bytes[i];
            void*  h_ptr = malloc(size);
            memset(h_ptr, 0, size);
            if(!this->setInputData(i, h_ptr, size)){
                return false;
            }
            free(h_ptr);
        }
        if(!this->infer()){
            return false;
        }
    }
    return true;
}
//----------------------------------------------------------------------------------------
void TrtInfer::showModelSummary(){
    for (int i = 0; i < this->input_names.size(); i++){
        std::cout << "Input " << i << ": " << this->input_names[i] << " -> ";
        nvinfer1::Dims tensorShape = this->engine->getTensorShape(this->input_names[i].data());
        if(isDynamic(tensorShape)){
            std::cout << "[Dynamic] ";
            std::cout << "Min: ";
            printDims(engine->getProfileShape(this->input_names[i].data(), ENGINE_PROFILE, nvinfer1::OptProfileSelector::kMIN));
            std::cout << "Opt: ";
            printDims(engine->getProfileShape(this->input_names[i].data(), ENGINE_PROFILE, nvinfer1::OptProfileSelector::kOPT));
            std::cout << "Max: ";
            printDims(engine->getProfileShape(this->input_names[i].data(), ENGINE_PROFILE, nvinfer1::OptProfileSelector::kMAX));
        }else{
            printDims(tensorShape);
        }
        std::cout << std::endl;
    }

    for(int i = 0; i < this->output_names.size(); i ++){
        std::cout << "Output " << i << ": " << this->output_names[i] << " -> ";
        printDims(this->engine->getTensorShape(this->output_names[i].data()));
        std::cout << std::endl;
    }
}
//----------------------------------------------------------------------------------------
void TrtInfer::showInferTime(int cnt){
    std::chrono::steady_clock::time_point Tbegin, Tend;
    float total_time = 0.0f;
    float max_time = 0.0f;
    float min_time = 100.0f;
    for (int i = 0; i < cnt; i++) {
        Tbegin = std::chrono::steady_clock::now();
        for (int i = 0; i < this->input_names.size(); i++) {
            nvinfer1::Dims dims = this->context->getTensorShape(this->input_names[i].data());
            size_t size = get_size_by_dims(dims) * this->input_type_bytes[i];
            void*  h_ptr = malloc(size);
            memset(h_ptr, 0, size);
            this->setInputData(i, h_ptr, size);
            free(h_ptr);
        }
        this->infer();
        Tend = std::chrono::steady_clock::now();
        float f = std::chrono::duration_cast <std::chrono::milliseconds> (Tend - Tbegin).count();
        if(f > max_time){
            max_time = f;
        }
        if(f < min_time){
            min_time = f;
        }
        total_time += f;
    }
    std::cout << "Min inference time: " << min_time << " ms" << std::endl;
    std::cout << "Max inference time: " << max_time << " ms" << std::endl;
    std::cout << "Average inference time: " << total_time / cnt << " ms" << std::endl;
}
//----------------------------------------------------------------------------------------