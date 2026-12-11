"""
rag_analyst.py — RAG LLM Agent for Automated Threat Reporting

This module connects the Explainable AI (SHAP) layer to a Local LLM (Ollama).
It takes the anomalous flow and its SHAP feature attributions, retrieves
relevant MITRE ATT&CK framework tactics from a ChromaDB vector store,
and asks the LLM to generate a professional cyber threat incident report.
"""

import os
import json
import requests
import chromadb
from dataclasses import dataclass
from typing import List, Dict, Any
import logging
import re

logger = logging.getLogger(__name__)

@dataclass
class CIPHERAlert:
    """Dataclass bridging the Neural Network -> SHAP -> LLM"""
    flow_id: str
    predicted_attack: str
    confidence: str
    shap_features: List[Dict[str, Any]]  # List of dicts with feature, raw_value, impact


class RAGAnalyst:
    def __init__(self, ollama_model: str = "deepseek-r1:8b"):
        self.ollama_model = ollama_model
        self.ollama_url = "http://localhost:11434/api/generate"
        
        # ── Setup ChromaDB ────────────────────────────────────────────────
        self.db_dir = os.path.join(os.path.dirname(__file__), "..", "data", "chroma_db")
        os.makedirs(self.db_dir, exist_ok=True)
        self.chroma_client = chromadb.PersistentClient(path=self.db_dir)
        
        # Get or create the MITRE collection
        self.collection = self.chroma_client.get_or_create_collection(
            name="mitre_attack_kb",
            metadata={"hnsw:space": "cosine"}
        )
        
        # Seed the DB if it's empty
        if self.collection.count() == 0:
            self._seed_database()

    def _seed_database(self):
        """Loads the MITRE knowledge base into ChromaDB."""
        kb_path = os.path.join(os.path.dirname(__file__), "..", "data", "knowledge_base", "mitre_subset.json")
        try:
            with open(kb_path, 'r') as f:
                kb_data = json.load(f)
                
            documents = []
            metadatas = []
            ids = []
            
            for i, item in enumerate(kb_data):
                # The document is what gets vectorized
                doc = f"{item['name']} - {item['tactic']}. {item['description']}"
                documents.append(doc)
                metadatas.append({"id": item["id"], "name": item["name"], "tactic": item["tactic"]})
                ids.append(item["id"])
                
            self.collection.add(
                documents=documents,
                metadatas=metadatas,
                ids=ids
            )
            print(f"[RAG] Successfully ingested {len(documents)} MITRE ATT&CK techniques into ChromaDB.")
        except Exception as e:
            print(f"[RAG] Warning: Failed to seed database. {e}")

    def retrieve_context(self, attack_name: str, shap_features: List[Dict]) -> str:
        """Query ChromaDB for MITRE tactics matching the attack and features."""
        # Build a search query combining the network classification and key features
        top_feature_names = " ".join([f["feature"] for f in shap_features])
        query = f"{attack_name} utilizing network features {top_feature_names}"
        
        results = self.collection.query(
            query_texts=[query],
            n_results=2
        )
        
        context_blocks = []
        for doc, meta in zip(results['documents'][0], results['metadatas'][0]):
            context_blocks.append(f"MITRE {meta['id']} ({meta['name']} - {meta['tactic']}): {doc}")
            
        return "\n\n".join(context_blocks)

    def generate_report(self, alert: CIPHERAlert) -> str:
        """
        Retrieves context and queries the local Ollama LLM to generate a report.
        """
        # 1. Retrieve RAG Context
        context = self.retrieve_context(alert.predicted_attack, alert.shap_features)
        
        # 2. Format SHAP insights for the prompt
        shap_text = ""
        for i, f in enumerate(alert.shap_features, 1):
            shap_text += f"{i}. {f['feature']} (Value: {f['raw_value']:.2f}) -> {f['impact']} probability\n"
            
        # 3. Build Prompt
        prompt = f"""You are a senior Cyber Security SOC Analyst.
You have received an automated alert from the CIPHER Neural Network.

[ALERT DATA]
Flow ID: {alert.flow_id}
Detected Threat: {alert.predicted_attack} (Confidence: {alert.confidence})

[XAI SHAP EXPLANATION]
The neural network flagged this because of these key features:
{shap_text}

[MITRE ATT&CK CONTEXT (RAG)]
{context}

[TASK]
Write a concise, professional Incident Response Report. 
1. Summarize the threat based on the classification and SHAP features.
2. Map it to the provided MITRE ATT&CK context.
3. Recommend an immediate mitigation action.

Format it strictly with markdown headers. Keep it under 250 words. Do not use pleasantries.
"""

        # 4. Call Local LLM
        print(f"[RAG] Querying Local LLM ({self.ollama_model})...")
        payload = {
            "model": self.ollama_model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.3
            }
        }
        
        try:
            response = requests.post(self.ollama_url, json=payload, timeout=180)
            response.raise_for_status()
            full_response = response.json().get("response", "")
            
            # Clean up deepseek's internal <think> tags if present
            clean_response = re.sub(r'<think>.*?</think>', '', full_response, flags=re.DOTALL).strip()
            return clean_response
            
        except requests.exceptions.RequestException as e:
            return f"Error contacting Ollama: {e}"


if __name__ == "__main__":
    # ── Smoke Test ────────────────────────────────────────────────────────────
    print("Testing RAG Analyst Pipeline...")
    
    # 1. Create a mock alert (simulating output from explainer.py)
    mock_alert = CIPHERAlert(
        flow_id="Port_80 -> Port_54321",
        predicted_attack="DoS attacks-Hulk",
        confidence="98.5%",
        shap_features=[
            {"feature": "IN_BYTES", "raw_value": 450000.0, "impact": "Increases", "shap_value": 0.8},
            {"feature": "FLOW_DURATION_MILLISECONDS", "raw_value": 12.0, "impact": "Increases", "shap_value": 0.5},
            {"feature": "TCP_FLAGS", "raw_value": 18.0, "impact": "Increases", "shap_value": 0.3}
        ]
    )
    
    # 2. Run Analyst
    analyst = RAGAnalyst(ollama_model="deepseek-r1:8b")
    report = analyst.generate_report(mock_alert)
    
    print("\n" + "="*60)
    print("[AI] CIPHER AUTOMATED INCIDENT REPORT")
    print("="*60)
    print(report)
    print("="*60)
