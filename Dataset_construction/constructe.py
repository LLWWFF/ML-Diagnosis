import tool
import math
import networkx as nx
import random

def construct_matrix(nodes, faulty_nodes, res_count_PMC, res_count_MMX):
    matrix = []
    for node in nodes:
        pmc_value = res_count_PMC.get(node, 0)
        mmx_value = res_count_MMX.get(node, 0)
        fault_status = 'F' if node in faulty_nodes else 'FF'
        matrix.append([node, pmc_value, mmx_value, fault_status])

    return matrix


def construct_matrix_Power(G, nodes, faulty_nodes, res_count_PMC, res_count_MMX):
    matrix = []
    for node in nodes:
        pmc_value = res_count_PMC.get(node, 0)
        mmx_value = res_count_MMX.get(node, 0)
        degree_value = G.degree(node)
        fault_status = 'F' if node in faulty_nodes else 'FF'
        matrix.append([node, pmc_value, mmx_value, degree_value, fault_status])

    return matrix

def data_gen_Sn(n, num_faulty_nodes):
    """
    生成Sn图模型的故障诊断数据并保存为CSV文件。

    该函数通过生成指定规模的Sn图，随机选择故障节点，分别使用PMC和MMX模型进行诊断，
    统计诊断结果中各值的出现次数，最终构建包含节点信息、故障节点及两种模型诊断统计结果的矩阵，
    并将其保存为CSV文件。

    参数:
        n (int): Sn图的阶数，用于确定图的规模和结构。
        num_faulty_nodes (int): 随机生成的故障节点数量。

    返回值:
        None: 函数将结果直接保存至CSV文件，无显式返回值。
    """
    G = tool.generate_graph_Sn(n)
    faulty_nodes = tool.generate_random_fault_nodes(G, num_faulty_nodes)
    PMC_res = tool.PMC(G, faulty_nodes)
    MMX_res = tool.MMX(G, faulty_nodes)
    res_count_PMC = tool.count_value_occurrences_PMC(PMC_res)
    res_count_MMX = tool.count_value_occurrences_MMX(MMX_res)
    nodes = G.nodes()
    res = construct_matrix(nodes, faulty_nodes, res_count_PMC, res_count_MMX)
    filename = f'S{n}_nodes{math.factorial(n)}_numFaulty{num_faulty_nodes}'
    filename_CSV = tool.save_to_csv(filename, res)
    tool.insert_column_to_csv(filename_CSV,4,'degree',n-1)
    filename_CSV_ = f'特征工程_{filename_CSV}.csv'
    tool.add_features(filename_CSV,filename_CSV_)


def data_gen_Qn(n, num_faulty_nodes):
    G = tool.generate_graph_Qn(n)
    faulty_nodes = tool.generate_random_fault_nodes(G, num_faulty_nodes)
    PMC_res = tool.PMC(G, faulty_nodes)
    MMX_res = tool.MMX(G, faulty_nodes)
    res_count_PMC = tool.count_value_occurrences_PMC(PMC_res)
    res_count_MMX = tool.count_value_occurrences_MMX(MMX_res)
    nodes = G.nodes()
    res = construct_matrix(nodes, faulty_nodes, res_count_PMC, res_count_MMX)
    filename = f'Q{n}_nodes{2 ** n}_numFaulty{num_faulty_nodes}'
    filename_CSV = tool.save_to_csv(filename, res)
    tool.insert_column_to_csv(filename_CSV,4,'degree',n)
    filename_CSV_ = f'特征工程_{filename_CSV}.csv'
    tool.add_features(filename_CSV,filename_CSV_)

def data_gen_BCubenk(n, k, num_faulty_nodes):
    G = tool.generate_graph_BCubenk(n, k)
    print(G)
    print(G.nodes())
    print(G.edges())
    faulty_nodes = tool.generate_random_fault_nodes(G, num_faulty_nodes)
    PMC_res = tool.PMC(G, faulty_nodes)
    MMX_res = tool.MMX(G, faulty_nodes)
    res_count_PMC = tool.count_value_occurrences_PMC(PMC_res)
    res_count_MMX = tool.count_value_occurrences_MMX(MMX_res)
    nodes = G.nodes()
    res = construct_matrix(nodes, faulty_nodes, res_count_PMC, res_count_MMX)
    filename = f'BCube({n},{k})_nodes{len(G.nodes())}_numFaulty{num_faulty_nodes}'
    filename_CSV = tool.save_to_csv(filename, res)
    tool.insert_column_to_csv(filename_CSV,4,'degree',(k+1)*(n-1))
    filename_CSV_ = f'特征工程_{filename_CSV}.csv'
    tool.add_features(filename_CSV,filename_CSV_)
