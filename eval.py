"""
评估脚本
使用 ROUGE 指标评估模型在测试集上的性能
"""

import os
import argparse
import json
from typing import List, Dict

import torch
from torch.utils.data import DataLoader
from transformers import T5ForConditionalGeneration, T5Tokenizer
from tqdm import tqdm
import numpy as np

from dataset import SAMSumDataset, get_tokenizer

try:
    from rouge_score import rouge_scorer
    ROUGE_AVAILABLE = True
except ImportError:
    ROUGE_AVAILABLE = False
    print("Warning: rouge_score not installed. ROUGE metrics will not be computed.")
    print("Install with: pip install rouge-score")


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="评估短文本摘要模型")
    
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="模型路径（训练后的模型目录）"
    )
    parser.add_argument(
        "--base_model",
        type=str,
        default="google/flan-t5-small",
        help="基础模型名称（用于加载tokenizer）"
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "validation", "test"],
        help="评估哪个数据集划分"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=8,
        help="评估批次大小"
    )
    parser.add_argument(
        "--max_source_length",
        type=int,
        default=512,
        help="输入文本最大长度"
    )
    parser.add_argument(
        "--max_target_length",
        type=int,
        default=64,
        help="生成摘要最大长度"
    )
    parser.add_argument(
        "--num_beams",
        type=int,
        default=4,
        help="beam search 的 beam 数量"
    )
    parser.add_argument(
        "--length_penalty",
        type=float,
        default=2.0,
        help="长度惩罚系数"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="评估设备"
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default=None,
        help="保存评估结果的文件路径"
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=None,
        help="评估样本数量（用于快速测试）"
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        default=None,
        help="数据集缓存目录"
    )
    
    return parser.parse_args()


def compute_rouge_scores(
    predictions: List[str],
    references: List[str],
    use_stemmer: bool = True
) -> Dict[str, float]:
    """
    计算 ROUGE 分数
    
    Args:
        predictions: 预测摘要列表
        references: 参考摘要列表
        use_stemmer: 是否使用词干提取
    
    Returns:
        包含 ROUGE-1, ROUGE-2, ROUGE-L 的 F1 分数
    """
    if not ROUGE_AVAILABLE:
        return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
    
    scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"],
        use_stemmer=use_stemmer
    )
    
    scores = {"rouge1": [], "rouge2": [], "rougeL": []}
    
    for pred, ref in zip(predictions, references):
        score = scorer.score(ref, pred)
        scores["rouge1"].append(score["rouge1"].fmeasure)
        scores["rouge2"].append(score["rouge2"].fmeasure)
        scores["rougeL"].append(score["rougeL"].fmeasure)
    
    return {
        "rouge1": np.mean(scores["rouge1"]) * 100,
        "rouge2": np.mean(scores["rouge2"]) * 100,
        "rougeL": np.mean(scores["rougeL"]) * 100
    }


def generate_summaries(
    model: T5ForConditionalGeneration,
    tokenizer: T5Tokenizer,
    dataloader: DataLoader,
    device: str,
    max_target_length: int,
    num_beams: int,
    length_penalty: float
) -> tuple:
    """
    生成摘要
    
    Returns:
        (predictions, references, sources)
    """
    model.eval()
    
    predictions = []
    references = []
    sources = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Generating"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            
            # 生成摘要
            generated_ids = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_length=max_target_length,
                num_beams=num_beams,
                length_penalty=length_penalty,
                early_stopping=True,
                no_repeat_ngram_size=2
            )
            
            # 解码生成的摘要
            generated_summaries = tokenizer.batch_decode(
                generated_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True
            )
            
            predictions.extend(generated_summaries)
            
            # 解码输入文本（用于展示）
            source_texts = tokenizer.batch_decode(
                input_ids,
                skip_special_tokens=True
            )
            sources.extend(source_texts)
            
            # 获取参考摘要（需要从原始数据中获取）
            # 这里我们需要从 dataset 中获取原始摘要
            # 由于 batch 中 labels 可能包含 -100，我们需要另外处理
    
    return predictions, sources


def evaluate_model(args):
    """主评估函数"""
    print("=" * 50)
    print("Evaluation Arguments:")
    for key, value in vars(args).items():
        print(f"  {key}: {value}")
    print("=" * 50)
    
    # 加载模型和tokenizer
    print("\nLoading model and tokenizer...")
    
    # 尝试从训练后的模型路径加载
    if os.path.exists(args.model_path):
        tokenizer = T5Tokenizer.from_pretrained(args.model_path)
        model = T5ForConditionalGeneration.from_pretrained(args.model_path)
    else:
        print(f"Model path {args.model_path} not found, using base model {args.base_model}")
        tokenizer = T5Tokenizer.from_pretrained(args.base_model)
        model = T5ForConditionalGeneration.from_pretrained(args.base_model)
    
    model.to(args.device)
    
    # 加载数据集
    print(f"\nLoading {args.split} dataset...")
    dataset = SAMSumDataset(
        tokenizer=tokenizer,
        split=args.split,
        max_source_length=args.max_source_length,
        max_target_length=args.max_target_length,
        cache_dir=args.cache_dir
    )
    
    # 可选：限制样本数量
    if args.num_samples:
        from torch.utils.data import Subset
        dataset = Subset(dataset, range(min(args.num_samples, len(dataset))))
        print(f"Limited to {len(dataset)} samples for evaluation")
    
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )
    
    # 生成摘要
    print("\nGenerating summaries...")
    predictions, sources = generate_summaries(
        model=model,
        tokenizer=tokenizer,
        dataloader=dataloader,
        device=args.device,
        max_target_length=args.max_target_length,
        num_beams=args.num_beams,
        length_penalty=args.length_penalty
    )
    
    # 获取参考摘要
    print("\nExtracting reference summaries...")
    references = []
    
    # 需要从原始数据集获取参考摘要
    original_dataset = SAMSumDataset(
        tokenizer=tokenizer,
        split=args.split,
        max_source_length=args.max_source_length,
        max_target_length=args.max_target_length,
        cache_dir=args.cache_dir
    )
    
    num_samples = len(predictions) if args.num_samples is None else min(args.num_samples, len(original_dataset))
    for i in range(num_samples):
        raw_sample = original_dataset.get_raw_sample(i)
        references.append(raw_sample["summary"])
    
    # 计算 ROUGE 分数
    print("\nComputing ROUGE scores...")
    rouge_scores = compute_rouge_scores(predictions, references)
    
    print("\n" + "=" * 50)
    print("ROUGE Scores:")
    print(f"  ROUGE-1: {rouge_scores['rouge1']:.2f}")
    print(f"  ROUGE-2: {rouge_scores['rouge2']:.2f}")
    print(f"  ROUGE-L: {rouge_scores['rougeL']:.2f}")
    print("=" * 50)
    
    # 展示一些示例
    print("\nSample Results:")
    num_show = min(5, len(predictions))
    for i in range(num_show):
        print(f"\n--- Sample {i+1} ---")
        print(f"Source: {sources[i][:200]}...")
        print(f"Reference: {references[i]}")
        print(f"Prediction: {predictions[i]}")
    
    # 保存结果
    if args.output_file:
        results = {
            "rouge_scores": rouge_scores,
            "num_samples": len(predictions),
            "samples": []
        }
        
        for i in range(len(predictions)):
            results["samples"].append({
                "source": sources[i],
                "reference": references[i],
                "prediction": predictions[i]
            })
        
        with open(args.output_file, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print(f"\nResults saved to {args.output_file}")
    
    return rouge_scores


def main():
    args = parse_args()
    evaluate_model(args)


if __name__ == "__main__":
    main()
