"""
训练脚本
使用 google/flan-t5-small 在 SAMSum 数据集上进行摘要任务微调
"""

import os
import argparse
import json
from datetime import datetime
from typing import Optional

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import (
    T5ForConditionalGeneration,
    T5Tokenizer,
    get_linear_schedule_with_warmup,
    get_cosine_schedule_with_warmup
)
from tqdm import tqdm
import numpy as np

from dataset import SAMSumDataset, get_tokenizer


def set_seed(seed: int = 42):
    """设置随机种子以确保可复现性"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="训练短文本摘要模型")
    
    # 模型相关
    parser.add_argument(
        "--model_name",
        type=str,
        default="google/flan-t5-small",
        help="预训练模型名称"
    )
    
    # 数据相关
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
        help="目标摘要最大长度"
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        default=None,
        help="数据集缓存目录"
    )
    
    # 训练相关
    parser.add_argument(
        "--batch_size",
        type=int,
        default=8,
        help="训练批次大小"
    )
    parser.add_argument(
        "--eval_batch_size",
        type=int,
        default=8,
        help="评估批次大小"
    )
    parser.add_argument(
        "--num_epochs",
        type=int,
        default=3,
        help="训练轮数"
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=5e-5,
        help="学习率"
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=0.01,
        help="权重衰减"
    )
    parser.add_argument(
        "--warmup_ratio",
        type=float,
        default=0.1,
        help="预热比例"
    )
    parser.add_argument(
        "--max_grad_norm",
        type=float,
        default=1.0,
        help="梯度裁剪最大范数"
    )
    parser.add_argument(
        "--scheduler_type",
        type=str,
        default="linear",
        choices=["linear", "cosine"],
        help="学习率调度器类型"
    )
    
    # 输出相关
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./outputs",
        help="模型输出目录"
    )
    parser.add_argument(
        "--save_steps",
        type=int,
        default=500,
        help="每隔多少步保存一次模型"
    )
    parser.add_argument(
        "--eval_steps",
        type=int,
        default=500,
        help="每隔多少步评估一次"
    )
    parser.add_argument(
        "--logging_steps",
        type=int,
        default=100,
        help="每隔多少步记录一次日志"
    )
    
    # 其他
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="随机种子"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="训练设备"
    )
    parser.add_argument(
        "--resume_from",
        type=str,
        default=None,
        help="从检查点恢复训练"
    )
    
    return parser.parse_args()


def train_epoch(
    model: T5ForConditionalGeneration,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    device: str,
    max_grad_norm: float,
    epoch: int,
    logging_steps: int,
    global_step: int
) -> tuple:
    """
    训练一个 epoch
    
    Returns:
        (avg_loss, global_step)
    """
    model.train()
    total_loss = 0
    num_batches = 0
    
    progress_bar = tqdm(train_loader, desc=f"Epoch {epoch}")
    
    for batch in progress_bar:
        # 将数据移到设备上
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        
        # 前向传播
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )
        
        loss = outputs.loss
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        
        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        
        # 更新参数
        optimizer.step()
        scheduler.step()
        
        # 记录损失
        total_loss += loss.item()
        num_batches += 1
        global_step += 1
        
        # 更新进度条
        progress_bar.set_postfix({
            "loss": f"{loss.item():.4f}",
            "avg_loss": f"{total_loss / num_batches:.4f}",
            "lr": f"{scheduler.get_last_lr()[0]:.2e}"
        })
        
        # 日志记录
        if global_step % logging_steps == 0:
            avg_loss = total_loss / num_batches
            print(f"\nStep {global_step}: loss = {loss.item():.4f}, avg_loss = {avg_loss:.4f}")
    
    avg_loss = total_loss / num_batches
    return avg_loss, global_step


def evaluate(
    model: T5ForConditionalGeneration,
    eval_loader: DataLoader,
    device: str
) -> float:
    """
    评估模型
    
    Returns:
        平均损失
    """
    model.eval()
    total_loss = 0
    num_batches = 0
    
    with torch.no_grad():
        for batch in tqdm(eval_loader, desc="Evaluating"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            
            total_loss += outputs.loss.item()
            num_batches += 1
    
    avg_loss = total_loss / num_batches
    return avg_loss


def main():
    args = parse_args()
    
    # 设置随机种子
    set_seed(args.seed)
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 保存训练参数
    with open(os.path.join(args.output_dir, "training_args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    
    print("=" * 50)
    print("Training Arguments:")
    for key, value in vars(args).items():
        print(f"  {key}: {value}")
    print("=" * 50)
    
    # 加载 tokenizer
    print("\nLoading tokenizer...")
    tokenizer = get_tokenizer(args.model_name)
    
    # 加载数据集
    print("\nLoading datasets...")
    train_dataset = SAMSumDataset(
        tokenizer=tokenizer,
        split="train",
        max_source_length=args.max_source_length,
        max_target_length=args.max_target_length,
        cache_dir=args.cache_dir
    )
    
    eval_dataset = SAMSumDataset(
        tokenizer=tokenizer,
        split="validation",
        max_source_length=args.max_source_length,
        max_target_length=args.max_target_length,
        cache_dir=args.cache_dir
    )
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )
    
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )
    
    # 加载模型
    print("\nLoading model...")
    model = T5ForConditionalGeneration.from_pretrained(args.model_name)
    model.to(args.device)
    
    # 如果从检查点恢复
    if args.resume_from:
        print(f"\nResuming from {args.resume_from}")
        model.load_state_dict(torch.load(args.resume_from, map_location=args.device))
    
    # 打印模型参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # 设置优化器
    optimizer = AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay
    )
    
    # 计算总训练步数
    num_training_steps = len(train_loader) * args.num_epochs
    num_warmup_steps = int(num_training_steps * args.warmup_ratio)
    
    print(f"\nTotal training steps: {num_training_steps}")
    print(f"Warmup steps: {num_warmup_steps}")
    
    # 设置学习率调度器
    if args.scheduler_type == "linear":
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps
        )
    else:
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps
        )
    
    # 训练循环
    print("\n" + "=" * 50)
    print("Starting training...")
    print("=" * 50)
    
    best_eval_loss = float("inf")
    global_step = 0
    
    training_history = {
        "train_loss": [],
        "eval_loss": [],
        "learning_rate": []
    }
    
    for epoch in range(1, args.num_epochs + 1):
        print(f"\n--- Epoch {epoch}/{args.num_epochs} ---")
        
        # 训练
        train_loss, global_step = train_epoch(
            model=model,
            train_loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            device=args.device,
            max_grad_norm=args.max_grad_norm,
            epoch=epoch,
            logging_steps=args.logging_steps,
            global_step=global_step
        )
        
        # 评估
        print("\nRunning evaluation...")
        eval_loss = evaluate(model, eval_loader, args.device)
        
        print(f"\nEpoch {epoch} Results:")
        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Eval Loss: {eval_loss:.4f}")
        
        # 记录历史
        training_history["train_loss"].append(train_loss)
        training_history["eval_loss"].append(eval_loss)
        training_history["learning_rate"].append(scheduler.get_last_lr()[0])
        
        # 保存最佳模型
        if eval_loss < best_eval_loss:
            best_eval_loss = eval_loss
            best_model_path = os.path.join(args.output_dir, "best_model")
            model.save_pretrained(best_model_path)
            tokenizer.save_pretrained(best_model_path)
            print(f"  Saved best model to {best_model_path}")
        
        # 每个 epoch 结束后保存检查点
        checkpoint_path = os.path.join(args.output_dir, f"checkpoint_epoch_{epoch}")
        model.save_pretrained(checkpoint_path)
        tokenizer.save_pretrained(checkpoint_path)
        print(f"  Saved checkpoint to {checkpoint_path}")
    
    # 保存最终模型
    final_model_path = os.path.join(args.output_dir, "final_model")
    model.save_pretrained(final_model_path)
    tokenizer.save_pretrained(final_model_path)
    print(f"\nSaved final model to {final_model_path}")
    
    # 保存训练历史
    history_path = os.path.join(args.output_dir, "training_history.json")
    with open(history_path, "w") as f:
        json.dump(training_history, f, indent=2)
    print(f"Saved training history to {history_path}")
    
    print("\n" + "=" * 50)
    print("Training completed!")
    print(f"Best eval loss: {best_eval_loss:.4f}")
    print("=" * 50)


if __name__ == "__main__":
    main()
