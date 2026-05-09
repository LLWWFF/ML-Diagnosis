import constructe as con
import tool
import math

#lwf: 一步一步执行，一起执行会报错

#lwf 第一步：生成5-6维星图，并注入故障
# for n in range(5,7):
#     # 设置初始故障概率
#     faulty_probability = 0.1
#     # 计算当前节点数 n 的全排列总数作为样本空间大小
#     total_nodes_num = math.factorial(n)
#     # 逐步增加故障概率，从 0.1 到 0.5，生成对应的测试数据
#     while faulty_probability <= 0.5:
#         # 根据当前故障概率计算故障节点数量，并调用数据生成函数
#         con.data_gen_Sn(n, int(total_nodes_num * faulty_probability))
#         # 递增故障概率步长
#         faulty_probability += 0.1

#lwf 第二步：生成6-9维超立方体，并注入故障
# for n in range(6,10):
#     # 设置初始故障概率
#     faulty_probability = 0.1
#     # 计算当前总节点数
#     total_nodes_num = 2 ** n
#     # 逐步增加故障概率，从 0.1 到 0.5，生成对应的测试数据
#     while faulty_probability <= 0.5:
#         # 根据当前故障概率计算故障节点数量，并调用数据生成函数
#         con.data_gen_Qn(n, int(total_nodes_num * faulty_probability))
#         # 递增故障概率步长
#         faulty_probability += 0.1

#lwf 第三步：生成8-9维BCube，并注入故障
# for n in range(8,10):
#     for k in range(2,5):
#         faulty_probability = 0.1
#         total_nodes_num = pow(n,k+1)
#         while faulty_probability <= 0.5:
#             con.data_gen_BCubenk(n,k, int(total_nodes_num * faulty_probability))
#             faulty_probability += 0.1


#lwf 第四步：合并所有特征工程处理完的数据，需要将生成的“特征工程_”开头的所有csv文件放到同一个文件夹下，第一个参数是文件夹的绝对路径，第二个参数是合并后的文件名
# tool.merge_csv_files('/Users/lwf/Downloads/ML-Diagnosis-main/ML-Diagnosis-main/data', 'data.csv')

#lwf 第五步：打乱顺序
# tool.shuffle_csv_rows('/Users/lwf/Downloads/ML-Diagnosis-main/ML-Diagnosis-main/data/data.csv', 'data-shuff.csv')
