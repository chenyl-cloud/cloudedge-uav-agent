import json
import os
import jieba
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MODULE_DIR = os.path.dirname(os.path.realpath(__file__))
DEFAULT_KNOWLEDGE_BASE_PATH = os.path.join(MODULE_DIR, "knowledge_base.json")

class KnowledgeBase:
    def __init__(self, json_path=DEFAULT_KNOWLEDGE_BASE_PATH):
        self.json_path = json_path
        self.tasks = self.load_knowledge_base()
        self.vectorizer = TfidfVectorizer(tokenizer=self.chinese_tokenizer)
        self._fit_vectorizer()
    
    def load_knowledge_base(self):
        """加载知识库JSON文件"""
        if not os.path.exists(self.json_path):
            # 如果文件不存在，创建一个空的示例文件
            base_structure = {"tasks": []}
            with open(self.json_path, 'w', encoding='utf-8') as f:
                json.dump(base_structure, f, ensure_ascii=False, indent=2)
            return base_structure["tasks"]
        
        try:
            with open(self.json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                return data.get("tasks", [])
        except Exception as e:
            print(f"加载知识库时出错: {e}")
            return []
    
    def chinese_tokenizer(self, text):
        """中文分词器"""
        return list(jieba.cut(text))
    
    def _fit_vectorizer(self):
        """训练TF-IDF向量化器"""
        if not self.tasks:
            return
        
        instructions = [task["instruction"] for task in self.tasks]
        self.vectorizer.fit(instructions)
    
    def find_similar_task(self, user_input, threshold=0.3):
        """找到与用户输入最相似的任务并返回格式化后的示例"""
        if not self.tasks:
            return ""
        
        # 将用户输入转换为向量
        try:
            user_vector = self.vectorizer.transform([user_input])
        except:
            # 如果用户输入不在词汇表中，返回空字符串
            return ""
        
        # 计算与所有指令的相似度
        instructions = [task["instruction"] for task in self.tasks]
        instruction_vectors = self.vectorizer.transform(instructions)
        
        similarities = cosine_similarity(user_vector, instruction_vectors)
        max_similarity_idx = np.argmax(similarities)
        max_similarity = similarities[0, max_similarity_idx]

        print("=================\n")
        # print(max_similarity)
        print(str(self.tasks[max_similarity_idx]['instruction'])+ "的相似度为 "+ str(max_similarity) +"\n")
        
        # 如果相似度超过阈值，返回格式化后的示例
        if max_similarity >= threshold:
            similar_task = self.tasks[max_similarity_idx]
            return self.format_task_as_example(similar_task, 3)
        
        return ""
    
    def find_similar_task_topn(self, user_input, threshold=0.1):
        """找到与用户输入最相似的任务并返回格式化后的示例"""
        if not self.tasks:
            return ""
        
        # 将用户输入转换为向量
        try:
            user_vector = self.vectorizer.transform([user_input])
        except:
            # 如果用户输入不在词汇表中，返回空字符串
            return ""
        
        top_n = 2
        
        # 计算与所有指令的相似度
        instructions = [task["instruction"] for task in self.tasks]
        instruction_vectors = self.vectorizer.transform(instructions)
        
        similarities = cosine_similarity(user_vector, instruction_vectors)

        # 获取相似度最高的前n个索引
        top_indices = np.argsort(similarities[0])[-top_n:][::-1]  # 取前n个并降序排列
        top_similarities = similarities[0, top_indices]

        print("=================\n")
        for i, (idx, similarity) in enumerate(zip(top_indices, top_similarities)):
            print(f"第{i+1}相似任务: {self.tasks[idx]['instruction']} 的相似度为 {similarity:.4f}\n")
        
        # 任务示例序号
        initial_num = 3
        result_tasks = []
        for idx, similarity in zip(top_indices, top_similarities):
            if similarity >= threshold:
                similar_task = self.tasks[idx]
                formatted_task = self.format_task_as_example(similar_task, initial_num)
                result_tasks.append(formatted_task)

                initial_num = initial_num + 1
        
        # 根据需求返回列表或字符串

        result_tasks_str = "\n".join(result_tasks) if result_tasks else ""
        # print(result_tasks_str)

        # 返回字符串而不是列表
        return result_tasks_str
    
    def format_task_as_example(self, task, example_num):
        """将任务格式化为提示中的示例"""
        example_text = f"\n\n示例{example_num}: {task['instruction']}\n"
        
        step_count = 1
        for step in task['steps']:
            # 添加Thought
            if 'Thought' in step and step['Thought']:
                example_text += f"步骤{step_count}:\nThought: {step['Thought']}\n"
            
            # 添加Action
            if 'Action' in step and step['Action']:
                example_text += f"Action: {step['Action']}\n"
            
            # 添加Observation
            if 'Observation' in step and step['Observation']:
                example_text += f"Observation: {step['Observation']}\n"
            
            # 如果有Answer，添加Answer
            if 'Answer' in step and step['Answer']:
                example_text += f"Answer: {step['Answer']}\n"
            
            example_text += "\n"
            step_count += 1
        
        return example_text
    
    def add_new_task(self, instruction, steps):
        """添加新任务到知识库"""
        new_task = {
            "instruction": instruction,
            "steps": steps
        }
        self.tasks.append(new_task)
        self.save_knowledge_base()
        self._fit_vectorizer()  # 重新训练向量化器
    
    def save_knowledge_base(self):
        """保存知识库到JSON文件"""
        data = {"tasks": self.tasks}
        with open(self.json_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)


def initialize_knowledge_base(json_path=DEFAULT_KNOWLEDGE_BASE_PATH):
    """初始化知识库"""
    return KnowledgeBase(json_path)


# knowledge_base = initialize_knowledge_base()

# # 查找相似任务
# user_input = "无人机绕着绿色箱子飞行，轨迹为圆"
# similar_example = knowledge_base.find_similar_task(user_input)
# # print(similar_example)
