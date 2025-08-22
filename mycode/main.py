# from ProposedMethod.QueryEfficient.Scratch import Attack
import json
import time

#from sympy.physics.control.control_plots import plt
from sympy.printing.pytorch import torch

from ImageNetModels import ImageNetModel
from MOAA.MOAA import Attack
from Cifar10Models import Cifar10Model # Can be changes to ImageNetModels
from LossFunctions import UnTargeted, Targeted
import numpy as np
import argparse


import os
import numpy as np
from PIL import Image
import random
import pandas as pd
label_map = {}
# 在main.py开头添加以下代码
import tensorflow as tf
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        # 设置GPU内存按需增长
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(e)


def load_label_map(synset_words_file):
    """加载标签映射"""
    label_map = {}
    try:
        with open(synset_words_file, 'r', encoding='utf-8') as f:
            for idx, line in enumerate(f.readlines()):
                parts = line.strip().split(' ', 1)
                if len(parts) < 2:
                    continue
                synset_id = parts[0]
                label_name = parts[1]
                label_map[idx] = label_name
        print(f"已加载标签映射，共 {len(label_map)} 个类别")
        return label_map
    except Exception as e:
        print(f"加载标签映射失败: {str(e)}")
        return {i: f"类别 {i}" for i in range(1000)}

def get_images_and_labels(num_samples=1, random_seed=None, target_size=(224, 224)):
    """
    随机选择指定数量的ImageNet验证集图片和标签

    参数:
        num_samples: 要加载的图片数量
        random_seed: 随机种子，用于可重复性

    返回:
        x_test: 图片数据数组 (num_samples, H, W, 3)
        y_test: 真实标签数组 (num_samples,)
        y_target: 目标攻击标签数组 (num_samples,)
    """
    # 验证集图片路径
    val_image_dir = r'D:\Imagenet\ILSVRC2012_img_val'

    # 标签文件路径
    val_label_file = r'D:\Imagenet\ILSVRC2012_devkit_t12\data\caffe_ilsvrc12\val.txt'
    synset_words_file = r'D:\Imagenet\ILSVRC2012_devkit_t12\data\caffe_ilsvrc12\synset_words.txt'

    # 1. 收集所有图片路径和标签
    image_paths = []
    image_labels = {}

    if not os.path.exists(val_image_dir):
        print(f"错误: 验证集目录不存在: {val_image_dir}")
        return np.array([]), np.array([]), np.array([])

    if not os.path.exists(val_label_file):
        print(f"错误: 标签文件不存在: {val_label_file}")
        return np.array([]), np.array([]), np.array([])

    try:
        with open(val_label_file, 'r') as f:
            for line in f.readlines():
                parts = line.strip().split()
                if len(parts) < 2:
                    continue
                img_name = parts[0]
                label_id = int(parts[1])  # 已经是0-based索引
                img_path = os.path.join(val_image_dir, img_name)
                if os.path.exists(img_path):
                    image_paths.append(img_path)
                    image_labels[img_name] = label_id
                else:
                    print(f"图片不存在: {img_path}")
    except Exception as e:
        print(f"加载标签文件失败: {str(e)}")
        return np.array([]), np.array([]), np.array([])

    # 2. 随机选择指定数量的图片
    if random_seed is not None:
        random.seed(random_seed)

    # 如果可用图片少于请求数量，调整数量
    if len(image_paths) < num_samples:
        num_samples = len(image_paths)
        print(f"警告: 可用图片不足，只使用 {num_samples} 张图片")

    try:
        selected_images = random.sample(image_paths, num_samples)
    except ValueError as e:
        print(f"随机选择图片失败: {str(e)}")
        return np.array([]), np.array([]), np.array([])

    # 3. 加载选中的图片和标签
    x_test = []
    y_test = []
    y_target = []

    # 确保全局标签映射已加载
    global label_map
    if not label_map:
        label_map = load_label_map(synset_words_file)

    for img_path in selected_images:
        try:
            img_name = os.path.basename(img_path)
            label_id = image_labels.get(img_name, -1)

            if label_id == -1:
                print(f"警告: 图片 {img_name} 无标签信息，跳过")
                continue

            # 加载图像并预处理
            img = Image.open(img_path)
            img = img.convert('RGB')  # 确保是RGB格式

            width, height = img.size
            short_side = 256
            # 计算新尺寸
            if width < height:
                new_width = short_side
                new_height = int(height * (short_side / width))
            else:
                new_height = short_side
                new_width = int(width * (short_side / height))

            img = img.resize((new_width, new_height), Image.LANCZOS)

            # 2. 中心裁剪到224x224
            left = (new_width - 224) / 2
            top = (new_height - 224) / 2
            right = left + 224
            bottom = top + 224
            img = img.crop((left, top, right, bottom))

            # 转换为numpy数组并归一化到[0, 1]
            img = img.convert('RGB')
            img_array = np.array(img).astype(np.float32) / 255.0
            x_test.append(img_array)
            y_test.append(label_id)

            # 生成目标标签（用于目标攻击）
            target_label = np.random.randint(0, 1000)
            while target_label == label_id:  # 确保目标标签与真实标签不同
                target_label = np.random.randint(0, 1000)
            y_target.append(target_label)

            print(f"已加载图像: {img_name}, 标签: {label_id}, 目标标签: {target_label}")
        except Exception as e:
            print(f"加载图像 {img_path} 失败: {str(e)}")

    # 转换为numpy数组
    x_test = np.array(x_test)
    y_test = np.array(y_test)
    y_target = np.array(y_target)

    return x_test, y_test, y_target


def save_attack_results(save_dir, idx, model_name, attack_success, queries, attack_time,
                        original_image, adversarial_image, original_path,
                        true_label, adversarial_label, fitness_process):
    """
    保存攻击结果到指定目录
    """
    try:
        # 创建子目录
        img_save_dir = os.path.join(save_dir, f"image_{idx}")
        os.makedirs(img_save_dir, exist_ok=True)

        # 1. 保存原始图像和对抗样本图像
        # 原始图像处理
        if isinstance(original_image, torch.Tensor):
            orig_np = original_image.permute(1, 2, 0).cpu().numpy()
        else:
            orig_np = original_image

        # 对抗样本图像处理
        if isinstance(adversarial_image, torch.Tensor):
            adv_np = adversarial_image.permute(1, 2, 0).cpu().numpy()
        else:
            adv_np = adversarial_image

        # 确保在 [0, 1] 范围内
        orig_np = np.clip(orig_np, 0, 1)
        adv_np = np.clip(adv_np, 0, 1)

        # 转换为 uint8 并保存
        orig_img = Image.fromarray((orig_np * 255).astype(np.uint8))
        orig_img.save(os.path.join(img_save_dir, "original.png"))

        adv_img = Image.fromarray((adv_np * 255).astype(np.uint8))
        adv_img.save(os.path.join(img_save_dir, "adversarial.png"))

        # 2. 保存差异图像
        diff = np.abs(orig_np - adv_np)
        diff = np.clip(diff, 0, 1)
        diff_img = Image.fromarray((diff * 255).astype(np.uint8))
        diff_img.save(os.path.join(img_save_dir, "difference.png"))

        # 3. 新增L0/L2计算
        def calculate_metrics(orig, adv):
            diff = np.abs(orig - adv)
            # L0: 修改像素数量（变化量>阈值）
            l0 = np.sum(np.any(diff > 1e-2, axis=-1))  # 阈值设为0.01
            # L2: 欧氏距离
            #l2 = np.sqrt(np.sum(diff ** 2))
            l2=np.sqrt(np.sum((diff) ** 2))
            return l0, l2
        # 统一数据格式为numpy
        orig_np = original_image.numpy() if isinstance(original_image, torch.Tensor) else original_image
        adv_np = adversarial_image.numpy() if isinstance(adversarial_image, torch.Tensor) else adversarial_image
        # 计算指标
        l0, l2 = calculate_metrics(orig_np, adv_np)

        # 4. 保存元数据
        metadata = {
            "original_path": original_path,
            "true_label": int(true_label),  # 转换为 Python int
            "adversarial_label": int(adversarial_label),  # 转换为 Python int
            "attack_success": bool(attack_success),  # 确保是布尔类型
            "queries": int(queries),  # 转换为 Python int
            "attack_time": float(attack_time),  # 转换为 Python float
            "model_name": str(model_name),  # 确保是字符串
            "l0_norm": float(l0),
            "l2_norm": float(l2)
        }
        with open(os.path.join(img_save_dir, "metadata.json"), "w") as f:
            json.dump(metadata, f, indent=2)

        # 4. 保存完整结果数据
        result_data = {
            "original_image": orig_np,
            "adversarial_image": adv_np,
            "fitness_process": fitness_process,
            "metadata": metadata
        }
        np.save(os.path.join(img_save_dir, "attack_result.npy"), result_data)

        return True, l0, l2
    except Exception as e:
        print(f"保存结果时出错: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=1, help="0 or 1", type=int)
    parser.add_argument("--num_samples", type=int, default=1000, help="要处理的图片数量")
    parser.add_argument("--start", default=0, type=int)
    parser.add_argument("--save_directory", type=str, default="./results")
    parser.add_argument("--seed", type=int, default=0, help="随机种子")
    args = parser.parse_args()

    np.random.seed(args.seed)
    random.seed(args.seed)

    # 确保保存目录存在
    os.makedirs(args.save_directory, exist_ok=True)

    # 创建攻击统计文件
    result_file = os.path.join(args.save_directory, "attack_stats.csv")
    if not os.path.exists(result_file):
        with open(result_file, "w") as f:
            f.write("image_index,original_label,adversarial_label,attack_success,queries,time_seconds,model_name\n")

    x_test, y_test, y_target = get_images_and_labels(
        num_samples=args.num_samples,
        random_seed=args.seed,
        target_size=(224, 224)
    )
    correct_predictions = []  # 存储模型预测正确的图片索引
    successful_l2 = []
    attack_stats = []  # 存储攻击结果的统计数据
    successful_attacks = 0
    total_queries = 0
    total_time = 0
    total_l0, total_l2 = 0, 0

    model = ImageNetModel(args.model)
#################
    # 在攻击循环中使用
    for i in range(len(x_test)):
        orig_pred = model.predict(np.expand_dims(x_test[i], axis=0))
        pred_label = np.argmax(orig_pred[0])
        true_label = y_test[i]

        print(f"图片 {i}: 真实标签 {true_label}, 模型预测 {pred_label}")

        # 只选择模型预测正确的图片进行攻击
        if pred_label == true_label:
            correct_predictions.append(i)
            print(f"  √ 模型预测正确，将进行攻击")
        else:
            print(f"  × 模型预测错误，跳过攻击")
        # verify_model_prediction(model, x_test[i], y_test[i])
#############################


    t=0
    for i in correct_predictions:
        try:
            model = ImageNetModel(args.model)
            loss = UnTargeted(model, int(y_test[i]))

            params = {
                "x": x_test[i],
                "eps": 600,
                "iterations": 10000 // 2,
                "pc": 0.1,
                "pm": 0.4,
                "pop_size": 2,
                "zero_probability": 0.3,
                "include_dist": True,
                #"max_dist": 1,
                "p_size": 255.0/255.0,
                "tournament_size": 2,
                "save_directory": result_file  # 不再用于保存中间文件
            }

            print(f"开始攻击图片 {t + 1}/{len(correct_predictions)}...")
            start_time = time.time()
            attack = Attack(params)
            attack.attack(loss)
            attack_time = time.time() - start_time
            print(f"攻击完成! 耗时: {attack_time:.2f}秒")
            t=t+1
            # 直接从攻击对象获取结果
            if hasattr(attack, 'result_data'):
                result_data = attack.result_data
                if len(attack.result_data['front0_imgs']) > 0:
                    adv_img = attack.result_data['front0_imgs'][0]

                    # 使用模型预测对抗样本
                    adv_img_expanded = np.expand_dims(adv_img, axis=0)
                    preds = model.predict(adv_img_expanded)
                    pred_label = np.argmax(preds[0])
                    top5_indices = np.argsort(preds[0])[-5:][::-1]

                    print(f"攻击后图像预测: {pred_label} (应: {y_test[i]})")
                    print(f"Top-5预测: {top5_indices[-5:][::-1]}")

            attack_success = result_data.get('success', False)
            queries = result_data.get('queries', 0)
            adversarial_labels = result_data.get('adversarial_labels', [])
            adversarial_label = adversarial_labels[0] if adversarial_labels else -1
            front0_imgs = result_data.get('front0_imgs', [])
            adv_image = front0_imgs[0] if front0_imgs else None
            fitness_process = result_data.get('fitness_process', [])

            # 保存结果
            # 在攻击循环中替换原有的保存函数调用
            save_success, l0, l2 = save_attack_results(
                args.save_directory,
                i,
                f"ImageNetModel_{args.model}",
                attack_success,
                queries,
                attack_time,
                x_test[i],  # 原始图像
                adv_image,  # 对抗样本图像
                "N/A",  # 原始路径
                y_test[i],  # 真实标签
                adversarial_label,  # 对抗标签
                fitness_process,  # 适应度过程数据
            )

            if save_success:
                print(f"攻击结果保存成功: image_{t}")
            else:
                print(f"攻击结果保存失败: image_{t}")
            print(" " * 50)
            # 更新统计信息
            if attack_success:
                successful_attacks += 1
                total_l0 += l0
                total_l2 += l2
            total_queries += queries
            total_time += attack_time

            # 保存统计信息
            with open(result_file, "a") as f:
                f.write(
                    f"{i},{int(y_test[i])},{int(adversarial_label)},"  # 转换为 int
                    f"{int(attack_success)},{int(queries)},{float(attack_time):.2f},"
                    f"ImageNetModel_{args.model}\n"
                )
        except Exception as e:
            print(f"处理图片 {i} 时出错: {str(e)}")
            import traceback
            traceback.print_exc()
            # 记录错误到统计文件
            with open(result_file, "a") as f:
                f.write(f"{i},{y_test[i]},ERROR,0,0,0.0,ImageNetModel_{args.model}\n")

    # 打印最终统计信息
    avg_l0 = total_l0 / successful_attacks
    avg_l2 = total_l2 / successful_attacks
    print("\n攻击完成!")
    print(f"成功攻击次数: {successful_attacks}/{len(correct_predictions)}")
    print(f"总查询次数: {total_queries}")
    print(f"总耗时: {total_time:.2f}秒")
    print(f"平均查询次数: {total_queries / len(correct_predictions) if len(correct_predictions) > 0 else 0:.1f}")
    print(f"平均耗时: {total_time / len(correct_predictions) if len(correct_predictions) > 0 else 0:.2f}秒/图片")
    print(f"平均L0: {avg_l0:.2f}")
    print(f"平均L2: {avg_l2:.2f}")


if __name__ == "__main__":
    main()