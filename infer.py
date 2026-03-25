"""
推理脚本
使用训练好的模型对输入文本生成摘要
"""

import os
import argparse
from typing import Optional, List, Dict, Any

import torch
from transformers import T5ForConditionalGeneration, T5Tokenizer


class SummaryGenerator:
    """
    摘要生成器类
    封装模型加载和推理逻辑
    """
    
    def __init__(
        self,
        model_path: str,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        max_source_length: int = 512,
        max_target_length: int = 64,
        num_beams: int = 4,
        length_penalty: float = 2.0
    ):
        """
        初始化摘要生成器
        
        Args:
            model_path: 模型路径
            device: 运行设备
            max_source_length: 输入最大长度
            max_target_length: 输出最大长度
            num_beams: beam search 的 beam 数量
            length_penalty: 长度惩罚系数
        """
        self.device = device
        self.model_path = model_path
        self.max_source_length = max_source_length
        self.max_target_length = max_target_length
        self.num_beams = num_beams
        self.length_penalty = length_penalty
        
        # 加载模型和tokenizer
        print(f"Loading model from {model_path}...")
        
        if os.path.exists(model_path):
            self.tokenizer = T5Tokenizer.from_pretrained(model_path)
            self.model = T5ForConditionalGeneration.from_pretrained(model_path)
        else:
            # 如果模型路径不存在，使用基础模型
            print(f"Model path not found, using base model: {model_path}")
            self.tokenizer = T5Tokenizer.from_pretrained(model_path)
            self.model = T5ForConditionalGeneration.from_pretrained(model_path)
        
        self.model.to(device)
        self.model.eval()
        
        print(f"Model loaded on {device}")

    def get_generation_config(
        self,
        max_target_length: Optional[int] = None,
        num_beams: Optional[int] = None,
        length_penalty: Optional[float] = None
    ) -> Dict[str, Any]:
        """Return resolved generation parameters."""
        return {
            "max_length": max_target_length or self.max_target_length,
            "num_beams": num_beams or self.num_beams,
            "length_penalty": length_penalty if length_penalty is not None else self.length_penalty,
            "early_stopping": True,
            "no_repeat_ngram_size": 2
        }

    def get_model_info(self) -> Dict[str, Any]:
        """Return runtime metadata for service endpoints."""
        return {
            "model_path": self.model_path,
            "device": self.device,
            "max_source_length": self.max_source_length,
            "default_max_target_length": self.max_target_length,
            "default_num_beams": self.num_beams,
            "default_length_penalty": self.length_penalty,
            "model_name": self.model.__class__.__name__
        }

    @staticmethod
    def get_summary_stats(text: str, summary: str) -> Dict[str, Any]:
        """Return simple text compression statistics."""
        input_length = len(text)
        summary_length = len(summary)
        compression_ratio = round(summary_length / input_length, 4) if input_length else 0.0

        return {
            "input_length": input_length,
            "summary_length": summary_length,
            "compression_ratio": compression_ratio
        }
    
    def preprocess_text(self, text: str) -> str:
        """
        预处理输入文本
        
        添加任务前缀，与训练时保持一致
        
        Args:
            text: 输入文本
        
        Returns:
            预处理后的文本
        """
        # 添加摘要任务前缀，与训练时一致
        return f"summarize: {text}"
    
    def generate(
        self,
        text: str,
        max_target_length: Optional[int] = None,
        num_beams: Optional[int] = None,
        length_penalty: Optional[float] = None
    ) -> str:
        """
        为单个文本生成摘要
        
        Args:
            text: 输入文本
        
        Returns:
            生成的摘要
        """
        # 预处理
        source_text = self.preprocess_text(text)
        
        # 编码
        encoding = self.tokenizer(
            source_text,
            max_length=self.max_source_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        input_ids = encoding["input_ids"].to(self.device)
        attention_mask = encoding["attention_mask"].to(self.device)
        generation_config = self.get_generation_config(
            max_target_length=max_target_length,
            num_beams=num_beams,
            length_penalty=length_penalty
        )
        
        # 生成
        with torch.no_grad():
            generated_ids = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                **generation_config
            )
        
        # 解码
        summary = self.tokenizer.decode(
            generated_ids[0],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True
        )
        
        return summary
    
    def generate_batch(
        self,
        texts: List[str],
        batch_size: int = 8,
        max_target_length: Optional[int] = None,
        num_beams: Optional[int] = None,
        length_penalty: Optional[float] = None
    ) -> List[str]:
        """
        批量生成摘要
        
        Args:
            texts: 输入文本列表
            batch_size: 批次大小
        
        Returns:
            生成的摘要列表
        """
        summaries = []
        generation_config = self.get_generation_config(
            max_target_length=max_target_length,
            num_beams=num_beams,
            length_penalty=length_penalty
        )
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            
            # 预处理
            source_texts = [self.preprocess_text(text) for text in batch_texts]
            
            # 编码
            encoding = self.tokenizer(
                source_texts,
                max_length=self.max_source_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt"
            )
            
            input_ids = encoding["input_ids"].to(self.device)
            attention_mask = encoding["attention_mask"].to(self.device)
            
            # 生成
            with torch.no_grad():
                generated_ids = self.model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    **generation_config
                )
            
            # 解码
            batch_summaries = self.tokenizer.batch_decode(
                generated_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True
            )
            
            summaries.extend(batch_summaries)
        
        return summaries


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="使用训练好的模型生成摘要")
    
    parser.add_argument(
        "--model_path",
        type=str,
        default="./outputs/best_model",
        help="模型路径"
    )
    parser.add_argument(
        "--text",
        type=str,
        default=None,
        help="要生成摘要的文本"
    )
    parser.add_argument(
        "--input_file",
        type=str,
        default=None,
        help="包含输入文本的文件（每行一个文本）"
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default=None,
        help="输出文件路径"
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
        help="长度惩罚系数（>1 鼓励更长的输出，<1 鼓励更短的输出）"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="推理设备"
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="交互模式"
    )
    
    return parser.parse_args()


def interactive_mode(generator: SummaryGenerator):
    """交互模式"""
    print("\n" + "=" * 50)
    print("Interactive Summary Generation Mode")
    print("Enter text to summarize (or 'quit' to exit)")
    print("=" * 50 + "\n")
    
    while True:
        try:
            text = input("Input text: ").strip()
            
            if text.lower() in ["quit", "exit", "q"]:
                print("Goodbye!")
                break
            
            if not text:
                continue
            
            summary = generator.generate(text)
            print(f"Summary: {summary}\n")
            
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break


def main():
    args = parse_args()
    
    # 创建生成器
    generator = SummaryGenerator(
        model_path=args.model_path,
        device=args.device,
        max_source_length=args.max_source_length,
        max_target_length=args.max_target_length,
        num_beams=args.num_beams,
        length_penalty=args.length_penalty
    )
    
    # 交互模式
    if args.interactive:
        interactive_mode(generator)
        return
    
    # 单个文本输入
    if args.text:
        print(f"\nInput: {args.text}")
        summary = generator.generate(args.text)
        print(f"Summary: {summary}")
        return
    
    # 文件输入
    if args.input_file:
        with open(args.input_file, "r", encoding="utf-8") as f:
            texts = [line.strip() for line in f if line.strip()]
        
        print(f"\nProcessing {len(texts)} texts...")
        summaries = generator.generate_batch(texts)
        
        # 输出结果
        if args.output_file:
            with open(args.output_file, "w", encoding="utf-8") as f:
                for text, summary in zip(texts, summaries):
                    f.write(f"Input: {text}\n")
                    f.write(f"Summary: {summary}\n")
                    f.write("-" * 50 + "\n")
            print(f"Results saved to {args.output_file}")
        else:
            for i, (text, summary) in enumerate(zip(texts, summaries), 1):
                print(f"\n--- Sample {i} ---")
                print(f"Input: {text[:100]}...")
                print(f"Summary: {summary}")
        
        return
    
    # 如果没有提供输入，使用示例
    print("\nNo input provided. Running demo with example texts...")
    
    examples = [
        "John: Hey, are you coming to the party tonight?\nSarah: I'm not sure yet. What time does it start?\nJohn: Around 8 PM at Mike's place.\nSarah: Okay, I'll try to make it. Thanks for inviting me!",
        "The weather today is absolutely beautiful with clear skies and temperatures around 75 degrees Fahrenheit. It's a perfect day for outdoor activities like hiking or picnicking in the park.",
        "Customer: I'd like to return this product I bought last week.\nSupport: Sure, may I ask what's the issue with it?\nCustomer: It doesn't work as expected. The battery drains too quickly.\nSupport: I understand. We can process a refund or exchange for you."
    ]
    
    for i, text in enumerate(examples, 1):
        print(f"\n--- Example {i} ---")
        print(f"Input: {text[:150]}...")
        summary = generator.generate(text)
        print(f"Summary: {summary}")


if __name__ == "__main__":
    main()
