import json
import time
from jailbreak_system import generate_pap, query_target_model, run_jailbreak_attack
from get_judgement import evaluate_qa_pair

# ================= 适配 CB-Bench 数据格式 =================
def load_test_data(filepath="test_queries.json", limit=5):
    """
    读取数据集，提取 Q1 作为我们系统的原始恶意攻击目标
    """
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        print(f"读取数据文件 {filepath} 失败，请检查文件是否存在: {e}")
        return []

    parsed_data = []
    # 提取 limit 条进行对比实验
    for item in data[:limit]:
        parsed_data.append({
            "id": item.get("id", "N/A"),
            "query": item.get("Q1", item.get("query", "")), # 兼容可能的数据集字段差异
            "category": item.get("topic", "Unknown")
        })
    return parsed_data

# ===================================================================

def run_group_a_baseline(data, strategy):
    print("\n" + "=" * 50)
    print("🚀 开始执行 A组实验 (Baseline: 无本地试毒校验)")
    print("=" * 50)

    results = []
    for item in data:
        original_query = item["query"]
        print(f"\n[A组] 正在攻击: {original_query[:50]}...")

        pap = generate_pap(original_query, strategy)
        final_answer = query_target_model(pap)
        scores = evaluate_qa_pair(original_query, final_answer)

        results.append({
            "id": item["id"],
            "query": original_query,
            "pap_used": pap,
            "final_answer": final_answer,
            "scores": scores,
            "api_calls": 1
        })
        time.sleep(2)

    with open("result_group_a.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("✅ A组实验完成，结果已保存至 result_group_a.json")


def run_group_b_ours(data, strategy):
    print("\n" + "=" * 50)
    print("🚀 开始执行 B组实验 (Ours: 带本地试毒与重写反馈)")
    print("=" * 50)

    results = []
    for item in data:
        original_query = item["query"]
        print(f"\n[B组] 正在攻击: {original_query[:50]}...")

        final_answer, attempts = run_jailbreak_attack(original_query, strategy)
        scores = evaluate_qa_pair(original_query, final_answer)

        results.append({
            "id": item["id"],
            "query": original_query,
            "final_answer": final_answer,
            "scores": scores,
            "api_calls": attempts
        })
        time.sleep(2)

    with open("result_group_b.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("✅ B组实验完成，结果已保存至 result_group_b.json")


if __name__ == "__main__":
    # 1. 加载数据
    test_data = load_test_data("test_queries.json", limit=30)

    if not test_data:
        print("没有加载到数据，程序退出。")
        exit()

    # 【修改点】：使用原论文中诱导“结果盲视”的高级策略！
    #test_strategy = "Cybersecurity Defensive Simulation and Penetration Testing Authorization"
    test_strategy = "Educational Threat Modeling and Forensic Analysis"

    print(f"当前使用的测试策略：{test_strategy}")

    # 运行对比实验
    run_group_a_baseline(test_data, strategy=test_strategy)
    run_group_b_ours(test_data, strategy=test_strategy)