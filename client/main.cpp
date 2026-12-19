// cpp OpenCV DNN 客户端
// 由于cpp多文件编写比py麻烦很多，预处理函数不再分文件编写:p
#include<iostream>
#include<string>
#include<opencv2/opencv.hpp>
#include<algorithm>
#include<windows.h>
std::string PATH;                                       //待输入图片路径
const uchar INPUT_SIZE = 224;                           //预处理最终尺寸224*224
const float mean[3] = {0.485f, 0.456f, 0.406f};         //归一化所用均值
const float Std[3] = { 0.229f, 0.224f, 0.225f };        //归一化所用标准差
// 中文类别名，不想再写读文件了，直接在源码里写死了
const std::string class_names_zh[24] =  {
                                            "千早爱音", "迪奥", "波奇", "范马勇次郎", "初音未来", "伊地知虹夏",
                                            "重音", "喜多郁代", "鲁路修", "御坂美琴", "奶狗", "奶蛋",
                                            "奶蛙", "奶粉", "奶鼠", "豆奶", "凑企鹅", "阿尔托莉雅",
                                            "白井黑子", "明日香", "远坂凛", "友利奈绪", "夜神月", "山田凉"
                                        };
//res数组存储类别id和得分，便于排序取前三
struct lable
{
    int id;
    float logits;
    lable(int id, float logits) :id(id), logits(logits) {}
    lable() {}
}res[24];
//读图，转为三通道
cv::Mat read_img(std::string PATH)
{
    cv::Mat img = cv::imread(PATH, cv::IMREAD_UNCHANGED);
    cv::Mat new_img(img.rows, img.cols, CV_8UC3);
    //空图
    if (img.empty())
        return img;
    //灰度图
    else if (img.channels() == 1)
        cv::cvtColor(img, new_img, cv::COLOR_GRAY2BGR);
    //四通道图
    else if (img.channels() == 4)
    {
        //逐像素混合通道，公式与py部分一致
        for (int i = 0;i < img.rows;++i)
            for (int j = 0;j < img.cols;++j)
            {
                cv::Vec4b pixel = img.at<cv::Vec4b>(i, j);
                cv::Vec3b& newpixel = new_img.at<cv::Vec3b>(i, j);
                uchar b = pixel[0], g = pixel[1], r = pixel[2];
                float alpha = pixel[3] / 255.0f;
                newpixel[0] = b * alpha + (1.0f - alpha) * 114.0f;
                newpixel[1] = g * alpha + (1.0f - alpha) * 114.0f;
                newpixel[2] = r * alpha + (1.0f - alpha) * 114.0f;
            }
    }
    //三通道不处理
    else
        new_img = img;
    return new_img;
}
//缩放图像并填充灰色
cv::Mat letterbox(cv::Mat img)
{
    cv::Mat new_img(INPUT_SIZE, INPUT_SIZE, CV_8UC3, cv::Scalar(114, 114, 114));
    float N = min(INPUT_SIZE * 1.0f / img.rows, INPUT_SIZE * 1.0f / img.cols);
    int newrows = N * img.rows;
    int newcols = N * img.cols;
    cv::resize(img, img, cv::Size(newcols, newrows));
    int x = (INPUT_SIZE - newrows) / 2;
    int y = (INPUT_SIZE - newcols) / 2;
    for (int i = 0;i < newrows;++i)
        for (int j = 0;j < newcols;++j)
        {
            cv::Vec3b pixel = img.at<cv::Vec3b>(i, j);
            cv::Vec3b& newpixel = new_img.at<cv::Vec3b>(i + x, j + y);
            newpixel = pixel;
        }
    return new_img;
}
//归一化
cv::Mat normalization(cv::Mat img)
{
    cv::cvtColor(img, img, cv::COLOR_BGR2RGB);
    cv::Mat new_img(img.rows, img.cols, CV_32FC3);
    for (int i = 0;i < img.rows;++i)
        for (int j = 0;j < img.cols;++j)
        {
            cv::Vec3b pixel = img.at<cv::Vec3b>(i, j);
            cv::Vec3f& newpixel = new_img.at<cv::Vec3f>(i, j);
            for (int t = 0;t < 3;++t)
                newpixel[t] = (pixel[t] * 1.0f / 255.0f - mean[t]) / Std[t];
        }
    return new_img;
}

int main()
{
    SetConsoleOutputCP(CP_UTF8);
    std::cout << "Input the image's path: ";
    std::getline(std::cin, PATH);
    cv::Mat img = read_img(PATH);
    if (img.empty())
    {
        std::cerr << "Failed to read.\n";
        return -1;
    }
    img = letterbox(img);
    //测试预处理函数
    //cv::imwrite("C:/Users/25035/Desktop/onlyfans/university/AI/ai_final_project/anime_classify/sample/test_for_cppfunction.png", img);
    img = normalization(img);
    //转为blob
    cv::Mat blob = cv::dnn::blobFromImage(img, 1.0, cv::Size(INPUT_SIZE, INPUT_SIZE), cv::Scalar(), false, false, CV_32F);
    //创建网络net
    cv::dnn::Net net;
    net = cv::dnn::readNetFromONNX("C:/Users/25035/Desktop/onlyfans/university/AI/ai_final_project/anime_classify/model/model.onnx");
    net.setInput(blob);
    cv::Mat out = net.forward();
    for (int i = 0;i < 24;++i)
        res[i] = lable(i, out.at<float>(0, i));
    std::sort(res, res + 24, [](lable& a, lable& b) {return a.logits > b.logits;});
    //输出前3名中文类别名 + logits
    std::cout << "predicting result:\n";
    for (int i = 0; i < 3; ++i)
        std::cout << class_names_zh[res[i].id] << "  logits=" << res[i].logits << '\n';
    getchar();
    return 0;
}
//测试图像路径C:/Users/25035/Desktop/onlyfans/university/AI/ai_final_project/anime_classify/sample/sample.png
