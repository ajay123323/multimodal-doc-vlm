import os
import random
import json
import torch
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from torch.utils.data import Dataset
from typing import List, Dict, Any, Tuple
from config import config

class SyntheticDocumentGenerator:
    """Generates synthetic scanned invoices and receipts with visual noise for training & evaluation."""
    
    COMPANIES = ["AcroCorp Solutions", "Apex Global Tech", "HyperVerge Logistics", "VLM Dynamics Ltd", "Quantum Systems"]
    ITEMS = [
        ("VLM GPU Server Hour", 120.00),
        ("LoRA Training Module", 450.00),
        ("PyTorch Consulting", 300.00),
        ("DocVQA Data Annotation", 85.50),
        ("Cloud Inference Instance", 210.00)
    ]
    
    @staticmethod
    def generate_invoice(invoice_id: int, save_dir: str) -> Tuple[str, List[Dict[str, str]]]:
        os.makedirs(save_dir, exist_ok=True)
        img_w, img_h = 600, 800
        image = Image.new("RGB", (img_w, img_h), color=(250, 250, 248))
        draw = ImageDraw.Draw(image)
        
        company = random.choice(SyntheticDocumentGenerator.COMPANIES)
        inv_num = f"INV-2025-{1000 + invoice_id}"
        date_str = f"2025-0{random.randint(1,9)}-{random.randint(10,28)}"
        subtotal = 0.0
        
        # Header & Company
        draw.rectangle([20, 20, 580, 80], fill=(40, 50, 80))
        draw.text((30, 35), company.upper(), fill=(255, 255, 255))
        draw.text((450, 35), "TAX INVOICE", fill=(220, 220, 220))
        
        # Invoice metadata
        draw.text((40, 100), f"Invoice No: {inv_num}", fill=(0, 0, 0))
        draw.text((40, 125), f"Date: {date_str}", fill=(0, 0, 0))
        draw.text((400, 100), f"Status: PAID", fill=(30, 140, 30))
        
        # Line Items Table
        draw.line([(40, 170), (560, 170)], fill=(100, 100, 100), width=2)
        draw.text((40, 180), "Description", fill=(50, 50, 50))
        draw.text((450, 180), "Amount ($)", fill=(50, 50, 50))
        draw.line([(40, 205), (560, 205)], fill=(150, 150, 150), width=1)
        
        y_pos = 220
        selected_items = random.sample(SyntheticDocumentGenerator.ITEMS, k=random.randint(2, 4))
        for desc, price in selected_items:
            qty = random.randint(1, 3)
            item_total = price * qty
            subtotal += item_total
            draw.text((40, y_pos), f"{desc} (x{qty})", fill=(20, 20, 20))
            draw.text((450, y_pos), f"${item_total:.2f}", fill=(20, 20, 20))
            y_pos += 30
            
        tax = subtotal * 0.10
        grand_total = subtotal + tax
        
        # Total Summary Box
        draw.line([(40, y_pos + 10), (560, y_pos + 10)], fill=(100, 100, 100), width=2)
        draw.text((350, y_pos + 25), f"Subtotal: ${subtotal:.2f}", fill=(50, 50, 50))
        draw.text((350, y_pos + 50), f"Tax (10%): ${tax:.2f}", fill=(50, 50, 50))
        draw.rectangle([340, y_pos + 75, 560, y_pos + 110], fill=(230, 240, 250))
        draw.text((350, y_pos + 85), f"TOTAL: ${grand_total:.2f}", fill=(10, 30, 100))
        
        # Footer stamp / noise simulating scanned document
        draw.text((40, 740), "Thank you for your business! Document scanned via VLM Pipeline.", fill=(120, 120, 120))
        
        # Add slight scan blur & rotation artifact
        image = image.filter(ImageFilter.GaussianBlur(radius=0.3))
        
        image_filename = f"document_{invoice_id}.png"
        image_path = os.path.join(save_dir, image_filename)
        image.save(image_path)
        
        # QA Ground Truth pairs for Document VQA
        qa_pairs = [
            {"question": "What is the invoice number?", "answer": inv_num},
            {"question": "What is the company name?", "answer": company},
            {"question": "What is the invoice date?", "answer": date_str},
            {"question": "What is the total amount?", "answer": f"${grand_total:.2f}"}
        ]
        
        return image_path, qa_pairs

class DocumentVQADataset(Dataset):
    """PyTorch Dataset for Scanned Document VQA fine-tuning."""
    
    def __init__(self, data_samples: List[Dict[str, Any]], processor=None):
        self.data_samples = data_samples
        self.processor = processor
        
    def __len__(self):
        return len(self.data_samples)
        
    def __getitem__(self, idx):
        sample = self.data_samples[idx]
        image_path = sample["image_path"]
        question = sample["question"]
        answer = sample["answer"]
        
        image = Image.open(image_path).convert("RGB")
        
        if self.processor:
            prompt = f"Question: {question} Answer:"
            inputs = self.processor(images=image, text=prompt, return_tensors="pt")
            # Flatten batch dimension added by processor
            inputs = {k: v.squeeze(0) if torch.is_tensor(v) else v for k, v in inputs.items()}
            inputs["labels"] = answer
            return inputs
            
        return {
            "image": image,
            "image_path": image_path,
            "question": question,
            "answer": answer
        }

def prepare_synthetic_dataset(num_documents: int = 20) -> List[Dict[str, Any]]:
    """Generates synthetic dataset and returns flattened QA sample list."""
    save_dir = os.path.join(config.data_dir, "scanned_documents")
    all_samples = []
    
    print(f"[+] Generating {num_documents} synthetic scanned document images...")
    for i in range(1, num_documents + 1):
        img_path, qa_pairs = SyntheticDocumentGenerator.generate_invoice(i, save_dir)
        for qa in qa_pairs:
            all_samples.append({
                "doc_id": i,
                "image_path": img_path,
                "question": qa["question"],
                "answer": qa["answer"]
            })
            
    print(f"[+] Total Visual QA pairs created: {len(all_samples)}")
    return all_samples

if __name__ == "__main__":
    samples = prepare_synthetic_dataset(num_documents=5)
    ds = DocumentVQADataset(samples)
    first_item = ds[0]
    print(f"[+] Sample 0 Loaded successfully:")
    print(f"    - Image Path: {first_item['image_path']}")
    print(f"    - Question: {first_item['question']}")
    print(f"    - Answer: {first_item['answer']}")
