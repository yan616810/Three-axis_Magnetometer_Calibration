import serial
import csv
import re
import sys
from serial.tools import list_ports

# 串口配置
SERIAL_PORT = '/dev/ttyUSB0'  # 根据实际情况修改串口名称
BAUD_RATE = 115200
TIMEOUT = 1

# 正则表达式匹配数据格式
PATTERN = r'qmc\d+\s*->\s*x=([+-]?\d+)\s+y=([+-]?\d+)\s+z=([+-]?\d+)'

def list_available_ports():
    """列出所有可用的串口"""
    ports = list_ports.comports()
    if not ports:
        print("未找到可用串口")
        return []
    print("可用的串口:")
    for port, desc, hwid in ports:
        print(f"  {port}: {desc} ({hwid})")
    return ports

def main():
    ser = None
    try:
        # 检查串口是否存在
        print(f"尝试连接到串口: {SERIAL_PORT}")
        ports = list_available_ports()
        
        if not ports:
            print("\n错误: 在系统中找不到任何串口设备")
            print("请检查:")
            print("  1. USB串口设备是否已连接")
            print("  2. Linux系统是否已安装USB串口驱动 (通常是 ch340 或 ftdi)")
            print("  3. 当前用户是否有访问串口的权限")
            sys.exit(1)
        
        # 打开串口
        ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=TIMEOUT)
        print(f"✓ 已连接到串口: {SERIAL_PORT}，波特率: {BAUD_RATE}")
        print("等待数据... (按 Ctrl+C 停止)\n")

        # 打开CSV文件准备写入
        with open('3.usart1_输出.csv', 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            data_count = 0

            while True:
                try:
                    # 读取一行数据
                    if ser.in_waiting:
                        line = ser.readline().decode('utf-8', errors='ignore').strip()
                        if line:
                            # 使用正则表达式提取x, y, z值
                            match = re.search(PATTERN, line)
                            if match:
                                x, y, z = match.groups()
                                # 写入CSV文件
                                writer.writerow([x, y, z])
                                data_count += 1
                                print(f"[{data_count}] 写入数据: {x},{y},{z}")
                                csvfile.flush()  # 实时刷新文件
                            else:
                                print(f"⚠ 无法解析行: {line}")
                except KeyboardInterrupt:
                    print(f"\n\n✓ 已停止接收。共收集 {data_count} 条数据。")
                    break
                except Exception as e:
                    print(f"⚠ 读取数据时出错: {e}")
                    continue

        print(f"数据已保存到文件: magnetometer_data.csv")

    except serial.SerialException as e:
        print(f"✗ 串口错误: {e}")
        print("\n请检查:")
        print(f"  1. 串口地址 '{SERIAL_PORT}' 是否正确")
        print(f"  2. 串口设备是否已连接")
        print(f"  3. 其他程序是否占用了该串口")
        print(f"\n可用的串口列表:")
        list_available_ports()
        sys.exit(1)
    except Exception as e:
        print(f"✗ 程序错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    finally:
        if ser is not None and ser.is_open:
            ser.close()
            print("串口已关闭。")

if __name__ == "__main__":
    main()