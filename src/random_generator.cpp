/**
 * 密码学随机数生成器
 * 实现三种随机数生成算法：
 * 1. 标准rand()模数生成（有偏差）
 * 2. 拒绝采样法生成（无偏差）
 * 3. Box-Muller变换生成正态分布
 */

#include <iostream>
#include <fstream>
#include <vector>
#include <random>
#include <chrono>
#include <cmath>
#include <algorithm>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/**
 * 使用标准C库rand()生成[0, N-1]范围内的随机数
 * 注意：这种方法存在模数偏差问题
 *
 * 模数偏差的数学原因：
 * - rand()返回[0, RAND_MAX]范围内的整数
 * - 当RAND_MAX + 1不能被N整除时，某些数值出现的概率会略高
 * - 例如：RAND_MAX = 32767, N = 1000
 * - 32768 / 1000 = 32.768，意味着0-7的数字会出现33次，8-999的数字出现32次
 * - 这导致小数值的概率略高(33/32768 vs 32/32768)
 */
std::vector<int> generate_standard_rand(int N, int count) {
    std::vector<int> result;
    result.reserve(count);

    for (int i = 0; i < count; ++i) {
        result.push_back(rand() % N);
    }

    return result;
}

/**
 * 使用拒绝采样法生成严格无偏差的[0, N-1]均匀分布
 * 算法步骤：
 * 1. 计算最大无偏差范围：max_range = (RAND_MAX / N) * N
 * 2. 生成随机数，如果超出max_range则重新生成
 * 3. 对范围内的数取模得到结果
 */
std::vector<int> generate_secure_uniform(int N, int count) {
    std::vector<int> result;
    result.reserve(count);

    // 计算无偏差的最大范围
    int max_range = (RAND_MAX / N) * N;

    for (int i = 0; i < count; ++i) {
        int random_val;
        do {
            random_val = rand();
        } while (random_val >= max_range);  // 拒绝采样

        result.push_back(random_val % N);
    }

    return result;
}

/**
 * 使用Box-Muller变换生成正态分布随机数
 * Box-Muller变换原理：
 * 将两个独立的[0,1]均匀分布U1, U2转换为两个独立的标准正态分布
 * Z1 = sqrt(-2*ln(U1)) * cos(2*π*U2)
 * Z2 = sqrt(-2*ln(U1)) * sin(2*π*U2)
 * 然后通过线性变换得到指定均值和方差的分布
 */
std::vector<double> generate_normal_dist(double mu, double sigma, int count) {
    std::vector<double> result;
    result.reserve(count);

    std::default_random_engine generator;
    std::uniform_real_distribution<double> uniform_dist(0.0, 1.0);

    for (int i = 0; i < count; i += 2) {
        // 生成两个[0,1)范围内的均匀分布随机数
        double u1 = uniform_dist(generator);
        double u2 = uniform_dist(generator);

        // 避免对数函数出现无穷大
        if (u1 == 0.0) u1 = 1e-10;

        // Box-Muller变换
        double r = sqrt(-2.0 * log(u1));
        double theta = 2.0 * M_PI * u2;

        // 生成两个标准正态分布随机数
        double z1 = r * cos(theta);
        double z2 = r * sin(theta);

        // 线性变换到指定均值和方差
        result.push_back(mu + sigma * z1);

        // 如果还需要更多数据，添加第二个随机数
        if (i + 1 < count) {
            result.push_back(mu + sigma * z2);
        }
    }

    return result;
}

/**
 * 将整数向量写入CSV文件
 */
void write_to_csv(const std::vector<int>& data, const std::string& filename) {
    std::ofstream file(filename);
    if (!file.is_open()) {
        std::cerr << "无法打开文件: " << filename << std::endl;
        return;
    }

    file << "index,value\n";
    for (size_t i = 0; i < data.size(); ++i) {
        file << i << "," << data[i] << "\n";
    }
    file.close();
    std::cout << "已写入 " << data.size() << " 个数据到 " << filename << std::endl;
}

/**
 * 将浮点数向量写入CSV文件
 */
void write_to_csv(const std::vector<double>& data, const std::string& filename) {
    std::ofstream file(filename);
    if (!file.is_open()) {
        std::cerr << "无法打开文件: " << filename << std::endl;
        return;
    }

    file << "index,value\n";
    for (size_t i = 0; i < data.size(); ++i) {
        file << i << "," << data[i] << "\n";
    }
    file.close();
    std::cout << "已写入 " << data.size() << " 个数据到 " << filename << std::endl;
}

int main(int argc, char* argv[]) {
    // 设置随机种子
    srand(static_cast<unsigned int>(time(nullptr)));

    // 默认参数
    int count = 10000000;  // 10^7个数据
    int N = 1000;         // 模数
    double mu = 0.0;      // 正态分布均值
    double sigma = 1.0;   // 正态分布标准差

    // 解析命令行参数（如果有）
    if (argc > 1) {
        count = std::stoi(argv[1]);
    }
    if (argc > 2) {
        N = std::stoi(argv[2]);
    }
    if (argc > 3) {
        mu = std::stod(argv[3]);
    }
    if (argc > 4) {
        sigma = std::stod(argv[4]);
    }

    std::cout << "随机数生成器启动..." << std::endl;
    std::cout << "生成数量: " << count << std::endl;
    std::cout << "模数 N: " << N << std::endl;
    std::cout << "正态分布参数: μ=" << mu << ", σ=" << sigma << std::endl;

    // 1. 生成标准rand()随机数
    std::cout << "\n正在生成标准rand()随机数..." << std::endl;
    auto start_time = std::chrono::high_resolution_clock::now();
    auto standard_rand = generate_standard_rand(N, count);
    auto end_time = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);
    std::cout << "标准rand()生成完成，耗时: " << duration.count() << " ms" << std::endl;

    // 2. 生成拒绝采样随机数
    std::cout << "\n正在生成拒绝采样随机数..." << std::endl;
    start_time = std::chrono::high_resolution_clock::now();
    auto secure_uniform = generate_secure_uniform(N, count);
    end_time = std::chrono::high_resolution_clock::now();
    duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);
    std::cout << "拒绝采样生成完成，耗时: " << duration.count() << " ms" << std::endl;

    // 3. 生成正态分布随机数
    std::cout << "\n正在生成正态分布随机数..." << std::endl;
    start_time = std::chrono::high_resolution_clock::now();
    auto normal_dist = generate_normal_dist(mu, sigma, count);
    end_time = std::chrono::high_resolution_clock::now();
    duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);
    std::cout << "正态分布生成完成，耗时: " << duration.count() << " ms" << std::endl;

    // 写入文件
    std::cout << "\n正在写入文件..." << std::endl;
    write_to_csv(standard_rand, "standard_rand.csv");
    write_to_csv(secure_uniform, "secure_uniform.csv");
    write_to_csv(normal_dist, "normal_distribution.csv");

    std::cout << "\n随机数生成完成！" << std::endl;
    std::cout << "输出文件：" << std::endl;
    std::cout << "- standard_rand.csv (标准rand()，有模数偏差)" << std::endl;
    std::cout << "- secure_uniform.csv (拒绝采样，无偏差)" << std::endl;
    std::cout << "- normal_distribution.csv (正态分布)" << std::endl;

    return 0;
}