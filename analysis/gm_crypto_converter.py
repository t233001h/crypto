#!/usr/bin/env python3
#
# 将随机数序列转换为二进制格式供密评工具使用
#

import numpy as np
import pandas as pd
import struct
import os
from typing import List, Union
import argparse

class GMCryptoConverter:
    """
    国密密评工具数据转换器
    """

    def __init__(self):
        self.conversion_stats = {}

    def csv_to_binary_bitstream(self, csv_file: str, output_file: str, column: str = 'value') -> dict:
        """
        将CSV数据转换为位流格式（每个bit代表一个二进制位）

        Args:
            csv_file: 输入CSV文件路径
            output_file: 输出二进制文件路径
            column: CSV中的列名

        Returns:
            转换统计信息
        """
        print(f"转换 {csv_file} 到位流格式...")

        # 读取CSV数据
        df = pd.read_csv(csv_file)
        data = df[column].values

        # 将数据转换为二进制位流
        bitstream = []
        for value in data:
            # 取最低位作为bit流
            bit = value % 2
            bitstream.append(bit)

        # 将位流打包成字节
        byte_array = bytearray()
        for i in range(0, len(bitstream), 8):
            byte_val = 0
            for j in range(8):
                if i + j < len(bitstream):
                    byte_val |= (bitstream[i + j] << (7 - j))
            byte_array.append(byte_val)

        # 写入二进制文件
        with open(output_file, 'wb') as f:
            f.write(byte_array)

        # 统计信息
        stats = {
            'input_file': csv_file,
            'output_file': output_file,
            'original_count': len(data),
            'bit_count': len(bitstream),
            'byte_count': len(byte_array),
            'file_size_bytes': len(byte_array),
            'data_type': 'bitstream',
            'ones_count': sum(bitstream),
            'zeros_count': len(bitstream) - sum(bitstream),
            'ones_ratio': sum(bitstream) / len(bitstream)
        }

        self.conversion_stats[output_file] = stats

        print(f"转换完成: {len(bitstream):,} 位 -> {len(byte_array):,} 字节")
        print(f"输出文件: {output_file}")
        print(f"1的比例: {stats['ones_ratio']:.4f}")

        return stats



def main():
    """
    主函数 - 演示数据转换
    """
    print("国密（GM/T 0005）密评工具数据转换器")
    print("=" * 60)

    converter = GMCryptoConverter()

    # 转换标准rand()数据
    try:
        print("\n1. 转换标准rand()数据...")
        converter.csv_to_binary_bitstream('standard_rand.csv', 'standard_rand_bitstream.bin')

        # 转换拒绝采样数据
        print("\n2. 转换拒绝采样数据...")
        converter.csv_to_binary_bitstream('secure_uniform.csv', 'secure_uniform_bitstream.bin')


    except FileNotFoundError as e:
        print(f"错误: 找不到数据文件 {e}")
        print("请确保已运行 random_generator 生成数据")
    except Exception as e:
        print(f"转换过程中出现错误: {e}")

if __name__ == "__main__":
    main()