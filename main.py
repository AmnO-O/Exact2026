## Install necessary libraries
!pip install -U transformers accelerate bitsandbytes


# Login to Hugging Face Hub
from huggingface_hub import login
login(token="hf_XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX")


# Qwen3 - class
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


class Qwen3Chatbot:
    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-4B-Instruct-2507",
        load_in_4bit: bool = True,
    ):
        print(f"Đang khởi tạo model {model_name}...")

        self.model_name = model_name

        quantization_config = None
        torch_dtype = torch.float16

        if load_in_4bit:
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
               enable_thinking=False,
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map="auto",
            quantization_config=quantization_config,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model.config.pad_token_id = self.tokenizer.pad_token_id
        self.model.eval()

    def generate_response(
        self,
        user_input: str,
        system_prompt: str = "You are a helpful assistant.",
        max_new_tokens: int = 1024,
        do_sample: bool = False,
        temperature: float = 0.2,
        top_p: float = 0.9,
    ) -> str:
        messages = []

        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        messages.append({"role": "user", "content": user_input})

        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        model_inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)

        with torch.inference_mode():
            generated_ids = self.model.generate(
                **model_inputs,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                temperature=temperature if do_sample else None,
                top_p=top_p if do_sample else None,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        input_len = model_inputs.input_ids.shape[1]
        output_ids = generated_ids[0][input_len:]
        content = self.tokenizer.decode(output_ids, skip_special_tokens=True).strip()

        return content
    

### LFM chatbot
import torch


class LFMChatbot:
    def __init__(
        self,
        model_name: str = "LiquidAI/LFM2.5-1.2B-Instruct",
        load_in_4bit: bool = True,
    ):
        print(f"Đang khởi tạo model {model_name}...")

        self.model_name = model_name

        quantization_config = None
        torch_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

        if load_in_4bit:
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map="auto",
            quantization_config=quantization_config,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model.config.pad_token_id = self.tokenizer.pad_token_id
        self.model.eval()

    def generate_response(
        self,
        user_input: str,
        system_prompt: str = "You are a helpful assistant.",
        max_new_tokens: int = 1024,
        do_sample: bool = False,
        temperature: float = 0.1,
        top_p: float = 0.9,
        top_k: int = 50,
        repetition_penalty: float = 1.05,
    ) -> str:
        messages = []

        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        messages.append({"role": "user", "content": user_input})

        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        model_inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)

        generate_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "repetition_penalty": repetition_penalty,
        }

        if do_sample:
            generate_kwargs["temperature"] = temperature
            generate_kwargs["top_p"] = top_p
            generate_kwargs["top_k"] = top_k

        with torch.inference_mode():
            generated_ids = self.model.generate(
                **model_inputs,
                **generate_kwargs,
            )

        input_len = model_inputs.input_ids.shape[1]
        output_ids = generated_ids[0][input_len:]
        content = self.tokenizer.decode(output_ids, skip_special_tokens=True).strip()

        return content
    

### Logic pipeline

import json
import re
from typing import Any, Dict, List, Optional


class JSONParseError(Exception):
    pass


class LogicSolverDebateMoEFast:
    """
    Faster debate-style logic solver.

    Speed improvements:
      - Candidate B is conditional by default.
      - No ThreadPoolExecutor by default (usually slower on one GPU).
      - Much shorter prompts.
      - Smaller output schema and token budgets.
      - Batch all questions from the same premises in one call.

    External solve() contract:
      input : {"premises-NL": [...], "questions": [...]}
      output: single dict for 1 question
              {"results": [...]} for multiple questions
              {"results": []} for empty questions
    """

    def __init__(
        self,
        candidate_a_instance,
        candidate_b_instance=None,
        judge_instance=None,
        debate_mode: str = "conditional",   # "off" | "conditional" | "always"
        use_parallel_candidates: bool = False,
        low_conf_threshold: float = 0.65,
        max_retries: int = 1,
        candidate_max_tokens: int = 512,
        judge_max_tokens: int = 640,
        repair_max_tokens: int = 384,
    ):
        self.candidate_a = candidate_a_instance
        self.candidate_b = candidate_b_instance
        self.judge = judge_instance if judge_instance is not None else candidate_a_instance

        self.debate_mode = debate_mode
        self.use_parallel_candidates = use_parallel_candidates
        self.low_conf_threshold = low_conf_threshold
        self.max_retries = max_retries

        self.candidate_max_tokens = candidate_max_tokens
        self.judge_max_tokens = judge_max_tokens
        self.repair_max_tokens = repair_max_tokens

    # ------------------------------------------------------------------
    # Small JSON helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _strip(text: str) -> str:
        text = text.strip()
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r"^```(?:json|python)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
        return text.strip()

    def _extract_json(self, text: str) -> str:
        text = self._strip(text)
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            text = text[start:end + 1]
        text = re.sub(r",\s*([}\]])", r"\1", text)
        return text.strip()

    def _parse_json(self, text: str) -> Dict[str, Any]:
        try:
            return json.loads(self._extract_json(text))
        except Exception as exc:
            raise JSONParseError(f"JSON parse failed: {exc}\n---\n{text}")

    @staticmethod
    def _as_list(v: Any) -> list:
        if v is None:
            return []
        return v if isinstance(v, list) else [str(v)]

    @staticmethod
    def _as_str(v: Any) -> str:
        if isinstance(v, list):
            return " ".join(str(x) for x in v)
        return str(v) if v is not None else ""

    @staticmethod
    def _qtype(question: str) -> str:
        q = question.lower()
        if re.search(r"\n\s*[A-D]\.", question) or re.search(r"(?<!\w)[A-D]\.", question):
            return "mcq"
        if any(t in q for t in ["does it follow", "does ", "is it true", "whether", "can we conclude"]):
            return "yes_no"
        return "open"

    @staticmethod
    def _norm_answer(raw: Any, question: str) -> str:
        qt = LogicSolverDebateMoEFast._qtype(question)
        ans = str(raw).strip()

        if qt == "mcq":
            ans = ans.upper()
            if ans in {"A", "B", "C", "D"}:
                return ans
            m = re.search(r"\b([ABCD])\b", ans)
            return m.group(1) if m else "Unknown"

        if qt == "yes_no":
            low = ans.lower()
            if low.startswith("yes"):
                return "Yes"
            if low.startswith("no"):
                return "No"
            return "Unknown"

        return ans or "Unknown"

    def _fix_consistency(self, answer: str, explanation: str, question: str) -> str:
        """
        Small local sanity fix:
        if the explanation clearly says a different answer, trust the explanation.
        """
        qt = self._qtype(question)
        expl = explanation.lower()

        if qt == "yes_no":
            if "answer is yes" in expl or "therefore yes" in expl or "thus yes" in expl:
                return "Yes"
            if "answer is no" in expl or "therefore no" in expl or "thus no" in expl:
                return "No"
            if "yes is wrong" in expl or "no is wrong" in expl:
                # do not over-correct here; just keep the model answer
                return answer

        if qt == "mcq":
            for pat in [
                r"(?:correct|final|right)\s+(?:answer|option)\s+is\s+([ABCD])\b",
                r"(?:therefore|thus|hence)[,\s]+(?:option\s+)?([ABCD])\b",
                r"option\s+([ABCD])\s+(?:is correct|follows|is right)\b",
            ]:
                m = re.search(pat, expl, re.IGNORECASE)
                if m:
                    return m.group(1).upper()

        return answer

    # ------------------------------------------------------------------
    # Local repair for truncated JSON
    # ------------------------------------------------------------------

    @staticmethod
    def _try_close_truncated_json(text: str) -> Optional[Dict[str, Any]]:
        raw = text.strip()
        start = raw.find("{")
        if start == -1:
            return None
        raw = raw[start:]

        in_string = False
        escape_next = False
        stack: List[str] = []

        for ch in raw:
            if escape_next:
                escape_next = False
                continue
            if ch == "\\" and in_string:
                escape_next = True
                continue
            if ch == '"':
                in_string = not in_string
                continue
            if in_string:
                continue
            if ch in ("{", "["):
                stack.append(ch)
            elif ch in ("}", "]"):
                if stack:
                    stack.pop()

        suffix = []
        if in_string:
            suffix.append('"')
        for opener in reversed(stack):
            suffix.append("}" if opener == "{" else "]")

        if not suffix:
            return None

        patched = raw + "".join(suffix)
        patched = re.sub(r",\s*([}\]])", r"\1", patched)

        try:
            return json.loads(patched)
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Prompt builders
    # ------------------------------------------------------------------

    @staticmethod
    def _few_shot_block() -> str:
        # Keep this short for speed.
        return (
            "EXAMPLE INPUT:\n"
            + json.dumps(
                {
                    "premises-NL": [
                        "All students who study hard pass the exam.",
                        "Maria studies hard."
                    ],
                    "questions": ["Does it follow that Maria passes the exam?"]
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\nEXAMPLE OUTPUT:\n"
            + json.dumps(
                {
                    "answers": ["Yes"],
                    "explanations": [
                        "Maria studies hard. Hard study implies passing the exam. So yes."
                    ],
                    "fol": "StudiesHard(maria) -> PassesExam(maria)",
                    "cot": ["Q1: use modus ponens."],
                    "premises": [
                        "All students who study hard pass the exam.",
                        "Maria studies hard."
                    ],
                    "confidence": 0.99
                },
                ensure_ascii=False,
                indent=2,
            )
        )

    def _schema_block(self, n: int) -> str:
        return (
            "{\n"
            f'  "answers": [/* {n} items: A/B/C/D or Yes/No/Unknown */],\n'
            f'  "explanations": [/* {n} short items */],\n'
            '  "fol": "short shared logical summary",\n'
            '  "cot": ["Q1: step...", "Q2: step..."],\n'
            '  "premises": ["used premise 1", "used premise 2"],\n'
            '  "confidence": 0.0\n'
            "}"
        )

    def _candidate_prompt(self, premises_nl: List[str], questions: List[str], label: str) -> str:
        n = len(questions)
        prem_block = "\n".join(f"P{i+1}. {p}" for i, p in enumerate(premises_nl))
        q_block = "\n".join(f"Q{i+1}: {q}" for i, q in enumerate(questions))

        return (
            f"You are {label}, a formal logic solver.\n"
            "Use ONLY the premises.\n"
            "Return ONLY valid JSON.\n"
            "No markdown. No code fences. No extra text.\n"
            "Keep answers short and exact.\n"
            "For MCQ, return only A/B/C/D.\n"
            "For yes/no, return only Yes/No/Unknown.\n"
            "Keep explanations very short.\n"
            "cot must be short.\n\n"
            f"Premises:\n{prem_block}\n\n"
            f"Questions ({n}):\n{q_block}\n\n"
            f"Output schema:\n{self._schema_block(n)}\n\n"
            f"Few-shot:\n{self._few_shot_block()}\n\n"
            "Return JSON only."
        )

    def _judge_prompt(
        self,
        premises_nl: List[str],
        questions: List[str],
        draft_a: Dict[str, Any],
        draft_b: Optional[Dict[str, Any]],
    ) -> str:
        n = len(questions)
        prem_block = "\n".join(f"P{i+1}. {p}" for i, p in enumerate(premises_nl))
        q_block = "\n".join(f"Q{i+1}: {q}" for i, q in enumerate(questions))

        payload = {
            "premises-NL": premises_nl,
            "questions": questions,
            "candidate_a": draft_a,
        }
        if draft_b is not None:
            payload["candidate_b"] = draft_b

        return (
            "You are the final judge.\n"
            "Compare candidate answers against the premises only.\n"
            "Prefer the answer that is strictly entailed.\n"
            "If neither is entailed, use Unknown.\n"
            "Return ONLY valid JSON.\n"
            "No markdown. No code fences. No extra text.\n"
            "Keep explanations short.\n\n"
            f"Premises:\n{prem_block}\n\n"
            f"Questions ({n}):\n{q_block}\n\n"
            f"Payload:\n{json.dumps(payload, ensure_ascii=False, indent=2)}\n\n"
            f"Output schema:\n{self._schema_block(n)}\n\n"
            "Return JSON only."
        )

    # ------------------------------------------------------------------
    # Model calls
    # ------------------------------------------------------------------

    def _ask(self, chatbot, system: str, user: str, max_tokens: int) -> str:
        return chatbot.generate_response(
            user_input=user,
            system_prompt=system,
            max_new_tokens=max_tokens,
            do_sample=False,
            temperature=0.0,
            top_p=1.0,
        )

    def _call_with_retry(
        self,
        chatbot,
        system: str,
        user: str,
        max_tokens: int,
    ) -> Dict[str, Any]:
        budget = max_tokens
        last_raw = ""

        for _ in range(max(1, self.max_retries)):
            raw = self._ask(chatbot, system, user, budget)
            last_raw = raw
            try:
                return self._parse_json(raw)
            except JSONParseError:
                recovered = self._try_close_truncated_json(raw)
                if recovered is not None:
                    return recovered
                budget = int(budget * 1.25)

        # final fallback: try to repair with the same model once
        repair_prompt = (
            "The previous output was truncated or malformed.\n"
            "Return ONLY a corrected JSON object.\n\n"
            f"BROKEN OUTPUT:\n{last_raw}\n"
        )
        fixed = self._ask(chatbot, "Fix JSON only.", repair_prompt, self.repair_max_tokens)
        try:
            return self._parse_json(fixed)
        except Exception:
            recovered = self._try_close_truncated_json(fixed)
            if recovered is not None:
                return recovered
            raise JSONParseError(f"Could not repair JSON.\n---\n{fixed}")

    # ------------------------------------------------------------------
    # Normalize outputs
    # ------------------------------------------------------------------

    def _normalize_result(self, obj: Dict[str, Any], question: str, premises_nl: List[str]) -> Dict[str, Any]:
        if not isinstance(obj, dict):
            obj = {}

        ans = self._norm_answer(obj.get("answers", "Unknown"), question)
        expl = str(obj.get("explanations", "")).strip()
        ans = self._fix_consistency(ans, expl, question)

        try:
            conf = float(obj.get("confidence", 0.5))
        except Exception:
            conf = 0.5
        conf = max(0.0, min(1.0, conf))

        return {
            "question": question,
            "answer": ans,
            "explanation": expl or "The conclusion follows from the premises.",
            "fol": self._as_str(obj.get("fol", "")),
            "cot": self._as_list(obj.get("cot", [])),
            "premises": self._as_list(obj.get("premises", premises_nl)),
            "confidence": conf,
        }

    def _normalize_batch(self, obj: Dict[str, Any], questions: List[str], premises_nl: List[str]) -> List[Dict[str, Any]]:
        if not isinstance(obj, dict):
            obj = {}

        answers = self._as_list(obj.get("answers", []))
        explanations = self._as_list(obj.get("explanations", []))
        fol_shared = self._as_str(obj.get("fol", ""))
        cot_shared = self._as_list(obj.get("cot", []))
        premises_used = self._as_list(obj.get("premises", premises_nl))

        try:
            conf = float(obj.get("confidence", 0.5))
        except Exception:
            conf = 0.5
        conf = max(0.0, min(1.0, conf))

        # Split cot items by Q1:/Q2: prefix if present.
        cot_per_q: List[List[str]] = [[] for _ in questions]
        for step in cot_shared:
            m = re.match(r"Q(\d+)\s*:", str(step), re.IGNORECASE)
            if m:
                idx = int(m.group(1)) - 1
                if 0 <= idx < len(questions):
                    cot_per_q[idx].append(str(step))

        results: List[Dict[str, Any]] = []
        for i, q in enumerate(questions):
            raw_answer = answers[i] if i < len(answers) else "Unknown"
            raw_expl = explanations[i] if i < len(explanations) else ""
            ans = self._norm_answer(raw_answer, q)
            ans = self._fix_consistency(ans, raw_expl, q)

            if not raw_expl:
                raw_expl = "The conclusion follows from the premises."

            results.append(
                {
                    "question": q,
                    "answer": ans,
                    "explanation": raw_expl.strip(),
                    "fol": fol_shared,
                    "cot": cot_per_q[i] if cot_per_q[i] else [f"Q{i+1}: read premises and check entailment."],
                    "premises": premises_used,
                    "confidence": conf,
                }
            )

        return results

    # ------------------------------------------------------------------
    # Debate policy
    # ------------------------------------------------------------------

    def _needs_candidate_b(self, draft_a: Dict[str, Any], question_count: int) -> bool:
        if self.debate_mode == "off":
            return False
        if self.debate_mode == "always":
            return True

        # conditional mode:
        # only pay for Candidate B if A looks uncertain, or if there are multiple questions.
        if question_count > 1:
            return True

        try:
            conf = float(draft_a.get("confidence", 0.0))
        except Exception:
            conf = 0.0
        if conf < self.low_conf_threshold:
            return True

        ans = str(draft_a.get("answers", "Unknown"))
        if not ans or "Unknown" in ans:
            return True

        return False

    # ------------------------------------------------------------------
    # Main solve
    # ------------------------------------------------------------------

    def solve_batch(self, premises_nl: List[str], questions: List[str]) -> Dict[str, Any]:
        if not isinstance(premises_nl, list):
            premises_nl = [str(premises_nl)]
        if not isinstance(questions, list):
            questions = [str(questions)]

        if not questions:
            return {"results": []}

        system_c = (
            "You are a formal logic solver. "
            "Return one compact JSON object only."
        )
        system_j = (
            "You are the final logic judge. "
            "Return one compact JSON object only."
        )

        prompt_a = self._candidate_prompt(premises_nl, questions, "Candidate A")
        draft_a_raw = self._call_with_retry(
            self.candidate_a,
            system_c,
            prompt_a,
            self.candidate_max_tokens,
        )
        draft_a = draft_a_raw if isinstance(draft_a_raw, dict) else {}

        draft_b: Optional[Dict[str, Any]] = None
        if self.candidate_b is not None and self._needs_candidate_b(draft_a, len(questions)):
            prompt_b = self._candidate_prompt(premises_nl, questions, "Candidate B")
            draft_b_raw = self._call_with_retry(
                self.candidate_b,
                system_c,
                prompt_b,
                self.candidate_max_tokens,
            )
            draft_b = draft_b_raw if isinstance(draft_b_raw, dict) else {}

        # If no judge was provided, return Candidate A directly.
        if self.judge is None:
            if len(questions) == 1:
                return self._normalize_result(draft_a, questions[0], premises_nl)
            return {"results": self._normalize_batch(draft_a, questions, premises_nl)}

        judge_prompt = self._judge_prompt(premises_nl, questions, draft_a, draft_b)
        final_raw = self._call_with_retry(
            self.judge,
            system_j,
            judge_prompt,
            self.judge_max_tokens,
        )

        results = self._normalize_batch(final_raw, questions, premises_nl)

        if len(results) == 1:
            return results[0]
        return {"results": results}

    def solve(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        premises_nl = payload.get("premises-NL") or payload.get("premises") or []
        questions = payload.get("questions") or []

        if not isinstance(premises_nl, list):
            premises_nl = [str(premises_nl)]
        if not isinstance(questions, list):
            questions = [str(questions)]

        return self.solve_batch(premises_nl, questions)
    


global_chatbot = Qwen3Chatbot(model_name = "Qwen/Qwen3-4B-Instruct-2507")
coder_chatbot = Qwen3Chatbot(model_name = "Qwen/Qwen2.5-Coder-3B-Instruct")
review_chatbot = coder_chatbot


#new_chatbot = LFMChatbot("LiquidAI/LFM2.5-1.2B-Instruct")
#small_chatbot = Qwen3Chatbot("Phonsiri/Qwen3.5-0.8B-Distillation-Phase2")



reasoner = global_chatbot          # e.g. Qwen3-4B-Instruct
skeptic = coder_chatbot            # e.g. Qwen2.5-Coder-3B-Instruct
judge =  Qwen3Chatbot(model_name = "Qwen/Qwen2.5-7B-Instruct")    # best model if you want strongest final arbitration

LogicPipeline = LogicSolverDebateMoEFast(
    candidate_a_instance=reasoner,
    candidate_b_instance=skeptic,
    judge_instance=judge,
    debate_mode="conditional",       # "off" for fastest, "always" for full debate
    use_parallel_candidates=False,    # keep False on one GPU
    low_conf_threshold=0.65,
    max_retries=1,
    candidate_max_tokens=1024,
    judge_max_tokens=1024,
    repair_max_tokens=1024,
)

payload = {
    "premises-NL": [
        "If a Python code is well-tested, then the project is optimized.",
        "If a Python code does not follow PEP 8 standards, then it is not well-tested.",
        "All Python projects are easy to maintain.",
        "All Python code is well-tested.",
        "If a Python code follows PEP 8 standards, then it is easy to maintain.",
        "If a Python code is well-tested, then it follows PEP 8 standards.",
        "If a Python project is well-structured, then it is optimized.",
        "If a Python project is easy to maintain, then it is well-tested.",
        "If a Python project is optimized, then it has clean and readable code.",
        "All Python projects are well-structured.",
        "All Python projects have clean and readable code.",
        "There exists at least one Python project that follows best practices.",
        "There exists at least one Python project that is optimized.",
        "If a Python project is not well-structured, then it does not follow PEP 8 standards."
    ],
    "questions": [
        "Which conclusion follows with the fewest premises?\nA. If a Python project is not optimized, then it is not well-tested\nB. If all Python projects are optimized, then all Python projects are well-structured\nC. If a Python project is well-tested, then it must be clean and readable\nD. If a Python project is not optimized, then it does not follow PEP 8 standards",
        "Does it follow that if all Python projects are well-structured, then all Python projects are optimized, according to the premises?"
    ]
}


result = LogicPipeline.solve(payload)
print(json.dumps(result, ensure_ascii=False, indent=2))



import json
import time
import random
import pandas as pd

# ====================== LOAD DATA ======================
with open('/kaggle/input/datasets/ieltsmater/logic-based-educational-queries-exact/Logic_Based_Educational_Queries.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

print(f"Đã load {len(data)} records")

# ====================== SHUFFLE DATA ======================
def shuffle_data(data, seed=142):
    random.seed(seed)
    shuffled = data.copy()
    random.shuffle(shuffled)
    return shuffled

# ====================== MAIN BENCHMARK ======================
final_results = []
shuffled_data = shuffle_data(data, seed=142)
shuffled_data = shuffled_data[:50]

print(f"Đã shuffle với seed = 142 | Tổng records: {len(shuffled_data)}\n")

for record_idx, record in enumerate(shuffled_data, start=1):
    premises = record.get("premises-NL", [])
    questions = record.get("questions", [])
    ground_answers = record.get("answers", [])
    ground_explanations = record.get("explanation", [])
  
    print(f"=== Record {record_idx:3d} | {len(questions)} questions ===")
    record_start = time.time()
    
    try:
        # === XỬ LÝ TẤT CẢ QUESTIONS MỘT LẦN ===
        test_input = {
            "premises-NL": premises,
            "questions": questions   # Truyền toàn bộ danh sách
        }
        
        q_start = time.time()
        model_output = LogicPipeline.solve(test_input)   # Một lần gọi
        q_time = time.time() - q_start
        
        # Giả sử model_output là list kết quả tương ứng với từng question
        # Nếu output là dict hoặc cấu trúc khác, bạn cần điều chỉnh phần parse này
        if not isinstance(model_output, list):
            model_output = [model_output] * len(questions)  # fallback nếu trả về 1 item
        
        record_results = []
        for q_idx, (question, output) in enumerate(zip(questions, model_output), start=1):
            record_results.append({
                "question_idx": q_idx,
                "question": question,
                "model_response": output,
                "time_seconds": round(q_time / len(questions), 4) if len(questions) > 0 else 0,  # chia đều thời gian
                "status": "success"
            })
        
        print(f" ✓ Hoàn thành {len(questions)} questions | {q_time:.2f}s")
        
    except Exception as e:
        print(f" ✗ Error khi xử lý record: {e}")
        record_results = []
        for q_idx, question in enumerate(questions, start=1):
            record_results.append({
                "question_idx": q_idx,
                "question": question,
                "error": str(e),
                "time_seconds": 0,
                "status": "error"
            })
    
    record_total_time = time.time() - record_start
    
    final_results.append({
        "record_id": record_idx,
        "premises": premises,
        "questions": questions,
        "model_responses": record_results,
        "ground_truth_answers": ground_answers,
        "ground_truth_explanations": ground_explanations,
        "total_time_seconds": round(record_total_time, 4),
        "status": "success",
        "num_questions": len(questions)
    })
  
    print(f"✓ Hoàn thành record {record_idx} | Tổng: {record_total_time:.2f}s\n")

# ====================== SAVE RESULT ======================
with open('logic_benchmark_results.json', 'w', encoding='utf-8') as f:
    json.dump(final_results, f, indent=2, ensure_ascii=False)

# ====================== SUMMARY ======================
total_time = sum(x.get('total_time_seconds', 0) for x in final_results)
print("="*70)
print("✅ BENCHMARK HOÀN THÀNH!")
print("="*70)
print(f"Tổng records : {len(final_results)}")
print(f"Tổng thời gian : {total_time:.2f} giây")
print(f"Thời gian TB/record: {total_time/len(final_results):.2f} giây")
print(f"Kết quả đã lưu tại: logic_benchmark_results.json")