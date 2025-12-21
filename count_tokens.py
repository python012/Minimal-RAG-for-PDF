import os
import dashscope
from typing import List, Union, Dict

# 设置API key
dashscope.api_key = os.getenv("DASHSCOPE_API_KEY")


def count_tokens_for_embedding(texts: Union[str, List[str]], model="text-embedding-v4") -> Dict[str, any]: # type: ignore
    """
    计算Text Embedding V4模型的token消耗

    Args:
        texts: 单个字符串或字符串列表
        model: 模型名称，默认为text-embedding-v4

    Returns:
        包含token数量和验证结果的字典
    """
    if isinstance(texts, str):
        texts = [texts]

    # 确保输入是JSON格式的列表
    input_data = texts  # Dashscope期望的是纯文本列表

    try:
        # 正确的API调用格式
        response = dashscope.Tokenization.call(model=model, input=input_data)

        if response.status_code != 200:
            raise Exception(f"Tokenization API failed with status {response.status_code}: {response.message}")

        # 从API响应中获取token信息
        if hasattr(response, "output") and response.output:
            tokenization_result = response.output
            # 根据API响应结构调整
            if "token_counts" in tokenization_result:
                token_counts = tokenization_result["token_counts"]
            elif "tokens" in tokenization_result:
                # 另一种可能的响应格式
                token_counts = [len(tokens) for tokens in tokenization_result["tokens"]]
            else:
                raise Exception(f"Unexpected API response format: {tokenization_result}")
        else:
            raise Exception(f"No output in API response: {response}")

        total_tokens = sum(token_counts)

        # 检查是否超出限制
        within_limits = check_token_limits(texts, token_counts, model)

        result = {
            "total_tokens": total_tokens,
            "token_counts_per_text": token_counts,
            "text_count": len(texts),
            "model": model,
            "within_limits": within_limits,
            "raw_response": response,
        }

        return result

    except Exception as e:
        print(f"API调用详情 - model: {model}, input: {input_data}")
        raise e


def check_token_limits(texts: List[str], token_counts: List[int], model: str) -> bool:
    """检查是否超出token限制"""
    if model == "text-embedding-v4":
        # text-embedding-v4的具体限制
        max_batch_size = 10  # 一次最多10个文本
        max_tokens_per_text = 8192  # 每个文本最多8192个token

        if len(texts) > max_batch_size:
            print(f"警告：批次大小超过限制（{max_batch_size}），实际文本数量：{len(texts)}")
            return False

        for i, count in enumerate(token_counts):
            if count > max_tokens_per_text:
                print(f"警告：文本 {i+1} 超过token限制（{max_tokens_per_text}），实际token数：{count}")
                return False

        return True
    return True


# 调试函数：测试API连通性
def test_tokenization_api():
    """测试Tokenization API是否正常工作"""
    test_texts = ["这是一个测试文本", "这是第二个测试文本"]

    try:
        print("正在测试Tokenization API...")
        response = dashscope.Tokenization.call(model="text-embedding-v4", input=test_texts)

        print(f"API响应状态码: {response.status_code}")
        if response.status_code == 200:
            print("API调用成功！")
            print("响应内容:")
            print(response)
            return True
        else:
            print(f"API调用失败: {response.message}")
            return False
    except Exception as e:
        print(f"测试API时发生异常: {str(e)}")
        import traceback

        traceback.print_exc()
        return False


# 使用示例
if __name__ == "__main__":
    # 先测试API连通性
    print("=== API连通性测试 ===")
    if not test_tokenization_api():
        print("API测试失败，请检查网络连接和API key")
        exit(1)

    print("\n=== 实际token计算 ===")

    # 单个文本示例
    single_text = "这是一个测试文本，用于计算token数量。"
    try:
        result_single = count_tokens_for_embedding(single_text)
        print("\n单个文本token计算结果：")
        print(f"总token数: {result_single['total_tokens']}")
        print(f"是否在限制内: {result_single['within_limits']}")
        print(f"每个文本的token数: {result_single['token_counts_per_text']}")
    except Exception as e:
        print(f"计算单个文本token时出错: {e}")
        import traceback

        traceback.print_exc()

    # 多个文本示例
    texts = [
        "第一个测试文本",
        "第二个测试文本，这个文本会更长一些，包含更多的内容来测试token计算。",
        "第三个文本",
    ]
    try:
        result_multiple = count_tokens_for_embedding(texts)
        print("\n多个文本token计算结果：")
        print(f"总token数: {result_multiple['total_tokens']}")
        print(f"每个文本的token数: {result_multiple['token_counts_per_text']}")
        print(f"文本数量: {result_multiple['text_count']}")
        print(f"是否在限制内: {result_multiple['within_limits']}")
    except Exception as e:
        print(f"计算多个文本token时出错: {e}")
        import traceback

        traceback.print_exc()
