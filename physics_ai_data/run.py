#!/usr/bin/env python3
"""
主运行脚本
"""
import sys
import os

# 添加模块路径
sys.path.append(os.path.join(os.path.dirname(__file__), 'module1_data_generation'))
sys.path.append(os.path.join(os.path.dirname(__file__), 'module2_ai_models'))
sys.path.append(os.path.join(os.path.dirname(__file__), 'module3_main'))

from module3_main.main_app import enhanced_main

if __name__ == "__main__":
    enhanced_main()