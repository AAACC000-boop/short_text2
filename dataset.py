"""
数据集加载和预处理模块
使用 SAMSum 数据集进行短文本摘要任务
"""

import torch
from torch.utils.data import Dataset
from datasets import load_dataset
from transformers import T5Tokenizer
from typing import Dict, Optional, List
import os


class SAMSumDataset(Dataset):
    """
    SAMSum 对话摘要数据集
    
    SAMSum 是一个包含约16k对话的数据集，每个对话都有人工编写的摘要。
    适合短文本摘要任务，因为：
    1. 对话文本相对较短（平均约100词）
    2. 摘要简洁（平均约20词）
    3. 数据质量高，人工标注
    """
    
    def __init__(
        self,
        tokenizer: T5Tokenizer,
        split: str = "train",
        max_source_length: int = 512,
        max_target_length: int = 128,
        cache_dir: Optional[str] = None,
        local_data_path: Optional[str] = None
    ):
        """
        初始化数据集
        
        Args:
            tokenizer: T5 tokenizer
            split: 数据集划分 (train/validation/test)
            max_source_length: 输入文本最大长度
            max_target_length: 目标摘要最大长度
            cache_dir: 数据集缓存目录
            local_data_path: 本地数据路径（如果已下载）
        """
        self.tokenizer = tokenizer
        self.max_source_length = max_source_length
        self.max_target_length = max_target_length
        
        # 加载数据集
        if local_data_path and os.path.exists(local_data_path):
            # 从本地加载
            self.data = load_dataset(
                "json",
                data_files={split: os.path.join(local_data_path, f"{split}.json")},
                split=split
            )
        else:
            # 从 Hugging Face Hub 加载
            self.data = load_dataset(
                "samsum",
                split=split,
                trust_remote_code=True,
                cache_dir=cache_dir
            )
        
        print(f"Loaded {len(self.data)} samples for {split} split")
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        获取单个样本
        
        Returns:
            包含以下键的字典:
            - input_ids: 输入token IDs
            - attention_mask: 注意力掩码
            - labels: 目标token IDs（用于训练）
        """
        sample = self.data[idx]
        
        # 获取对话文本和摘要
        dialogue = sample["dialogue"]
        summary = sample["summary"]
        
        # 预处理：添加任务前缀，这是T5模型的标准做法
        # 对于摘要任务，使用 "summarize: " 前缀
        source_text = f"summarize: {dialogue}"
        
        # 编码输入文本
        # 使用 padding='max_length' 确保所有样本长度一致
        # truncation=True 确保超长文本被截断
        source_encoding = self.tokenizer(
            source_text,
            max_length=self.max_source_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        # 编码目标摘要
        # 注意：labels 不需要特殊 token，使用 T5 的 pad_token_id 作为 ignore_index
        target_encoding = self.tokenizer(
            summary,
            max_length=self.max_target_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        # 准备 labels
        # 将 padding token 替换为 -100，这样在计算 loss 时会被忽略
        labels = target_encoding["input_ids"].squeeze()
        labels[labels == self.tokenizer.pad_token_id] = -100
        
        return {
            "input_ids": source_encoding["input_ids"].squeeze(),
            "attention_mask": source_encoding["attention_mask"].squeeze(),
            "labels": labels
        }
    
    def get_raw_sample(self, idx: int) -> Dict:
        """获取原始样本（用于调试和展示）"""
        return self.data[idx]


class NewsSummaryDataset(Dataset):
    """
    备选数据集：CNN/DailyMail 新闻摘要数据集
    
    这是一个更大的数据集，但文本较长。
    这里提供一个简化版本，只取前几句话作为输入。
    """
    
    def __init__(
        self,
        tokenizer: T5Tokenizer,
        split: str = "train",
        max_source_length: int = 512,
        max_target_length: int = 64,
        cache_dir: Optional[str] = None,
        max_samples: Optional[int] = None
    ):
        self.tokenizer = tokenizer
        self.max_source_length = max_source_length
        self.max_target_length = max_target_length
        
        # 加载数据集
        self.data = load_dataset(
            "cnn_dailymail",
            "3.0.0",
            split=split,
            cache_dir=cache_dir
        )
        
        # 可选：限制样本数量
        if max_samples:
            self.data = self.data.select(range(min(max_samples, len(self.data))))
        
        print(f"Loaded {len(self.data)} samples for {split} split")
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.data[idx]
        
        # 使用文章的前几句话作为输入（模拟短文本）
        article = sample["article"]
        # 简单截取前512个字符作为短文本
        if len(article) > 512:
            article = article[:512]
        
        highlights = sample["highlights"]
        
        source_text = f"summarize: {article}"
        
        source_encoding = self.tokenizer(
            source_text,
            max_length=self.max_source_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        target_encoding = self.tokenizer(
            highlights,
            max_length=self.max_target_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        labels = target_encoding["input_ids"].squeeze()
        labels[labels == self.tokenizer.pad_token_id] = -100
        
        return {
            "input_ids": source_encoding["input_ids"].squeeze(),
            "attention_mask": source_encoding["attention_mask"].squeeze(),
            "labels": labels
        }


def get_tokenizer(model_name: str = "google/flan-t5-small") -> T5Tokenizer:
    """
    获取 T5 tokenizer
    
    Args:
        model_name: 模型名称
    
    Returns:
        T5Tokenizer 实例
    """
    tokenizer = T5Tokenizer.from_pretrained(model_name)
    return tokenizer


def create_dataloaders(
    tokenizer: T5Tokenizer,
    batch_size: int = 8,
    max_source_length: int = 512,
    max_target_length: int = 64,
    num_workers: int = 0,
    cache_dir: Optional[str] = None,
    dataset_type: str = "samsum"
) -> tuple:
    """
    创建训练、验证和测试数据加载器
    
    Args:
        tokenizer: T5 tokenizer
        batch_size: 批次大小
        max_source_length: 输入最大长度
        max_target_length: 目标最大长度
        num_workers: 数据加载线程数
        cache_dir: 数据缓存目录
        dataset_type: 数据集类型 ("samsum" 或 "cnn_dailymail")
    
    Returns:
        (train_loader, val_loader, test_loader)
    """
    DatasetClass = SAMSumDataset if dataset_type == "samsum" else NewsSummaryDataset
    
    train_dataset = DatasetClass(
        tokenizer=tokenizer,
        split="train",
        max_source_length=max_source_length,
        max_target_length=max_target_length,
        cache_dir=cache_dir
    )
    
    val_dataset = DatasetClass(
        tokenizer=tokenizer,
        split="validation",
        max_source_length=max_source_length,
        max_target_length=max_target_length,
        cache_dir=cache_dir
    )
    
    test_dataset = DatasetClass(
        tokenizer=tokenizer,
        split="test",
        max_source_length=max_source_length,
        max_target_length=max_target_length,
        cache_dir=cache_dir
    )
    
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # 测试数据集加载
    print("Testing dataset loading...")
    
    tokenizer = get_tokenizer()
    
    # 测试 SAMSum 数据集
    print("\n=== Testing SAMSum Dataset ===")
    dataset = SAMSumDataset(
        tokenizer=tokenizer,
        split="test",
        max_source_length=512,
        max_target_length=64
    )
    
    print(f"Dataset size: {len(dataset)}")
    
    # 查看一个样本
    sample = dataset[0]
    print(f"Input IDs shape: {sample['input_ids'].shape}")
    print(f"Attention mask shape: {sample['attention_mask'].shape}")
    print(f"Labels shape: {sample['labels'].shape}")
    
    # 查看原始样本
    raw = dataset.get_raw_sample(0)
    print(f"\nOriginal dialogue:\n{raw['dialogue']}")
    print(f"\nOriginal summary:\n{raw['summary']}")
    
    # 解码验证
    decoded_input = tokenizer.decode(sample['input_ids'], skip_special_tokens=True)
    print(f"\nDecoded input:\n{decoded_input[:200]}...")
