import torch
from absl import logging
from src.modifiers import Modifier
from src.models.llm.llm_wrapper import LLM
import bitsandbytes as bnb


class BaseGLM(torch.nn.Module):
    r"""
    Base class for all Graph Language Models (GLMs).

    Args:
        llm (LLM): The language model to use.
        gnn (torch.nn.Module): The graph neural network to use.
        use_lora (bool): Whether to use LORA or not.
        projector_out_channels (int): The number of output channels of the projector. Should equal the LLM embedding size.
        n_gnn_toks (int): The number of GNN tokens to use in the LLM prompt.
    """

    def __init__(
        self,
        llm: LLM,
        gnn: torch.nn.Module,
        use_lora: bool = False,
        projector_out_channels: int = 64,
        n_gnn_toks: int = 1,
    ) -> None:
        super().__init__()
        self.llm = llm
        self.word_embedding = self.llm.word_embedding
        self.llm_generator = llm.llm
        self.gnn = gnn
        self.use_lora = use_lora
        self.n_gnn_toks = n_gnn_toks
        self.projector_out_channels = projector_out_channels
        self.projector = None
        generation_eos_ids = self.llm._generation_eos_token_ids()
        self.GENERATION_EOS_TOKEN_IDS = set(generation_eos_ids or [])
        #self.EOS_TOKEN_ID = llm.tokenizer("[/s]", add_special_tokens=False).input_ids[0]
        #self.LLM_EOS_TOKEN_ID = llm.tokenizer.eos_token_id

        if use_lora:
            from peft import (
                LoraConfig,
                get_peft_model,
                prepare_model_for_kbit_training,
            )

            target_modules = set()
            for name, module in self.llm_generator.named_modules():
                if isinstance(module, (torch.nn.Linear, bnb.nn.Linear4bit, bnb.nn.Linear8bitLt)):
                    target_modules.add(name.split(".")[-1])
            valid_attention_candidates = [
                "q_proj", "v_proj", "k_proj", "o_proj", 
                "qkv_proj", "out_proj", "Wqkv", "ids_shard"
            ]
            final_targets = [t for t in target_modules if t in valid_attention_candidates]
            if llm.model_name == "Qwen/Qwen3.5-2B":
                # Match the proven 4-bit LoRA smoke configuration.
                final_targets = ["q_proj", "v_proj"]
            elif len(final_targets) == 0:
                final_targets = ["q_proj", "v_proj"]  
            print(f"LoRA targets: {final_targets}")
            self.llm_generator = (
                prepare_model_for_kbit_training(
                    self.llm_generator,
                    use_gradient_checkpointing=True,
                )
            )
            config = LoraConfig(
                r=8,
                lora_alpha=16,
                lora_dropout=0.05,
                target_modules=final_targets,
                bias="none",
                task_type="CAUSAL_LM",
            )
            self.llm_generator = get_peft_model(self.llm_generator, config)
            self.llm_generator.print_trainable_parameters()
            """
            self.llm_generator = prepare_model_for_kbit_training(self.llm_generator)
            lora_r: int = 8
            lora_alpha: int = 16
            lora_dropout: float = 0.05
            lora_target_modules = ["q_proj", "v_proj"]
            config = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                target_modules=lora_target_modules,
                lora_dropout=lora_dropout,
                bias="none",
                task_type="CAUSAL_LM",
            )
            self.llm_generator = get_peft_model(self.llm_generator, config)"""

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(\n"
            f"  llm={self.llm},\n"
            f"  gnn={self.gnn},\n"
            f")"
        )

    """def get_context(self, data):
        context = data.context
        con = []
        for i in range(len(data.question)):
            tempcon = ""
            if context is not None:
                if type(context) == dict:
                    for key, value in context.items():
                        tempcon += key + ": " + value[i] + "\n"
                elif type(context[i]) == str:
                    tempcon = context[i]
                else:
                    raise TypeError(
                        f"Unsupported context type: {type(context)}. Expected dict or list."
                    )
            con.append(tempcon)
            
        return con"""
    
    def get_context(self, data):
        context = data.context
        context_mode = getattr(self, "context_mode", "full")
        context_perturbation = getattr(
            self,
            "context_perturbation",
            "none",
        )
        if context_perturbation == "constant_full":
            batch_size = len(data.question)
            context = {
                "Title": ["Research Paper"] * batch_size,
                "Abstract": ["This is a research paper."] * batch_size,
            }
        elif context_perturbation == "constant_title":
            batch_size = len(data.question)
            context = {
                "Title": ["Research Paper"] * batch_size,
                "Abstract": [""] * batch_size,
            }
        elif context_perturbation in ["shuffle", "cross_class_shuffle",]:
            shuffled_context_map = getattr(
                self,
                "shuffled_context_map",
                None,
            )
            if shuffled_context_map is None:
                raise RuntimeError(
                    "Context shuffle requested but "
                    "shuffled_context_map is missing."
                )
            if not hasattr(data, "node_id"):
                raise RuntimeError(
                    "Context shuffle requires node_id."
                )
            node_ids = data.node_id
            if torch.is_tensor(node_ids):
                node_ids = node_ids.view(-1).tolist()
            elif not isinstance(node_ids, (list, tuple)):
                node_ids = [node_ids]
            shuffled_titles = []
            shuffled_abstracts = []
            for node_id in node_ids:
                shuffled = shuffled_context_map[int(node_id)]
                shuffled_titles.append(
                    shuffled["Title"]
                )
                shuffled_abstracts.append(
                    shuffled["Abstract"]
                )
            context = {
                "Title": shuffled_titles,
                "Abstract": shuffled_abstracts,
            }
        con = []
        for i in range(len(data.question)):
            tempcon = ""
            if context is not None:
                if context_mode == "empty":
                    tempcon = ""
                elif type(context) == dict:
                    title = context.get("Title", [""] * len(data.question))
                    abstract = context.get("Abstract", [""] * len(data.question))
                    if context_mode == "full":
                        tempcon = f"Title: {title[i]}\nAbstract: {abstract[i]}\n"
                    elif context_mode == "no_title":
                        tempcon = f"Abstract: {abstract[i]}\n"
                    elif context_mode == "no_abstract":
                        tempcon = f"Title: {title[i]}\n"
                    else:
                        raise ValueError(f"Unknown context_mode: {context_mode}")
                elif type(context[i]) == str:
                    if context_mode == "full":
                        tempcon = context[i]
                    elif context_mode == "empty":
                        tempcon = ""
                    else:
                        tempcon = context[i]
                else:
                    raise TypeError(
                        f"Unsupported context type: {type(context)}. Expected dict or list."
                    )
            con.append(tempcon)
        return con

    """def _in_house_generate(self, inputs_embeds, attention_mask, max_length):
        embedding_layer = self.llm_generator.get_input_embeddings()

        outputs = self.llm_generator(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            past_key_values=None,
            use_cache=True,
        )

        past_key_values = outputs.past_key_values
        next_token_logits = outputs.logits[:, -1, :]
        next_token_id = next_token_logits.argmax(dim=-1, keepdim=True)

        generated_tokens = []

        print("\n" + "=" * 70)
        print("GENERATION DEBUG")
        print("max_length:", max_length)
        print("initial inputs_embeds shape:", tuple(inputs_embeds.shape))
        print("initial attention_mask shape:", tuple(attention_mask.shape))
        print("EOS ids:", self.GENERATION_EOS_TOKEN_IDS)
        print("tokenizer eos_token:", repr(self.llm.tokenizer.eos_token))
        print("tokenizer eos_token_id:", self.llm.tokenizer.eos_token_id)

        for step in range(max_length):
            token_id = next_token_id.item()

            token_text = self.llm.tokenizer.decode(
                [token_id],
                skip_special_tokens=False,
            )

            # Also inspect the most likely alternatives.
            probs = torch.softmax(next_token_logits.float(), dim=-1)
            top_probs, top_ids = torch.topk(probs, k=5, dim=-1)

            print(f"\nSTEP {step}")
            print(
                f"chosen: id={token_id}, "
                f"text={repr(token_text)}, "
                f"is_eos={token_id in self.GENERATION_EOS_TOKEN_IDS}"
            )

            print("top-5:")
            for rank in range(5):
                candidate_id = top_ids[0, rank].item()
                candidate_prob = top_probs[0, rank].item()
                candidate_text = self.llm.tokenizer.decode(
                    [candidate_id],
                    skip_special_tokens=False,
                )

                print(
                    f"  {rank + 1}. "
                    f"id={candidate_id:<7} "
                    f"p={candidate_prob:.6f} "
                    f"text={repr(candidate_text)} "
                    f"EOS={candidate_id in self.GENERATION_EOS_TOKEN_IDS}"
                )

            if token_id in self.GENERATION_EOS_TOKEN_IDS:
                print(">>> STOP REASON: EOS")
                break

            generated_tokens.append(next_token_id)

            if step == max_length - 1:
                print(">>> STOP REASON: max_length")
                break

            current_token_embedding = embedding_layer(next_token_id)

            attention_mask = torch.cat(
                [
                    attention_mask,
                    torch.ones(
                        (attention_mask.size(0), 1),
                        dtype=attention_mask.dtype,
                        device=attention_mask.device,
                    ),
                ],
                dim=1,
            )

            outputs = self.llm_generator(
                inputs_embeds=current_token_embedding,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                use_cache=True,
            )

            past_key_values = outputs.past_key_values
            next_token_logits = outputs.logits[:, -1, :]
            next_token_id = next_token_logits.argmax(dim=-1, keepdim=True)

        if generated_tokens:
            complete_ids = torch.cat(generated_tokens, dim=1)

            print(
                "\nCOMPLETE GENERATED IDS:",
                complete_ids[0].tolist()
            )
            print(
                "COMPLETE GENERATED TEXT:",
                repr(
                    self.llm.tokenizer.decode(
                        complete_ids[0],
                        skip_special_tokens=False,
                    )
                )
            )
        else:
            print("\nNO NON-EOS TOKENS GENERATED")

        print("=" * 70 + "\n")

        logging.debug(
            "Number of generated tokens: %d",
            len(generated_tokens),
        )

        if not generated_tokens:
            return torch.empty(
                (inputs_embeds.size(0), 0),
                dtype=torch.long,
                device=inputs_embeds.device,
            )

        return torch.cat(generated_tokens, dim=1)"""

    def _in_house_generate(self, inputs_embeds, attention_mask, max_length):
        embedding_layer = self.llm_generator.get_input_embeddings()

        outputs = self.llm_generator(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            past_key_values=None,
            use_cache=True,
        )
        past_key_values = outputs.past_key_values
        next_token_logits = outputs.logits[:, -1, :]
        next_token_id = next_token_logits.argmax(dim=-1, keepdim=True)

        generated_tokens = []

        for step in range(max_length):
            token_id = next_token_id.item()
            if token_id in self.GENERATION_EOS_TOKEN_IDS:
                break
            generated_tokens.append(next_token_id)
            if step == max_length - 1:
                break
            current_token_embedding = embedding_layer(next_token_id)
            attention_mask = torch.cat(
                            [
                                attention_mask,
                                torch.ones(
                                    (attention_mask.size(0), 1),
                                    dtype=attention_mask.dtype,
                                    device=attention_mask.device,
                                ),
                            ],
                            dim=1,
                        )
            outputs = self.llm_generator(
                inputs_embeds=current_token_embedding,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                use_cache=True,
            )
            past_key_values = outputs.past_key_values
            next_token_logits = outputs.logits[:, -1, :]
            next_token_id = next_token_logits.argmax(dim=-1, keepdim=True)

        logging.debug("Number of generated tokens: %d", len(generated_tokens),)
        if not generated_tokens:
            return torch.empty((inputs_embeds.size(0), 0), dtype=torch.long, device=inputs_embeds.device)
        return torch.cat(generated_tokens, dim=1)

    def generate(self, inputs_embeds, attention_mask, max_length, **kwargs):
        if self.llm.model_name == "Qwen/Qwen3.5-2B":
            # Delegate hybrid DeltaNet/attention cache management to HF.
            # Return token IDs to preserve the existing inference contract.
            eos_ids = sorted(self.GENERATION_EOS_TOKEN_IDS)
            gen_kwargs = dict(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                max_new_tokens=max_length,
                use_cache=True,
                do_sample=False,
                pad_token_id=self.llm.tokenizer.pad_token_id,
            )
            if eos_ids:
                gen_kwargs["eos_token_id"] = eos_ids
            result = self.llm_generator.generate(**gen_kwargs)
            return result.sequences if hasattr(result, "sequences") else result
        # if "llama" in self.llm.model_name.lower():
        #     return self.llm_generator.generate(
        #         inputs_embeds=inputs_embeds,
        #         attention_mask=attention_mask,
        #         max_length=max_length,
        #         **kwargs,
        #     )
        # else:
        return self._in_house_generate(inputs_embeds, attention_mask, max_length)

    @torch.no_grad()
    def generate_batched(self, inputs_embeds, attention_mask, max_length):
        eos_ids = sorted(self.GENERATION_EOS_TOKEN_IDS)
        kwargs = {
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "max_new_tokens": max_length,
            "use_cache": True,
            "do_sample": False,
            "pad_token_id": self.llm.tokenizer.pad_token_id,
        }
        if eos_ids:
            kwargs["eos_token_id"] = eos_ids
        return self.llm_generator.generate(**kwargs)

    def prepare_projector(self):
        r"""
        Prepares the projector for the GNN.
        This method should be implemented by subclasses.
        """
        raise NotImplementedError

    def load_projector(self, path):
        r"""
        Loads the projector from a file.
        """
        self.projector.load_state_dict(torch.load(path, weights_only=False))
        logging.info("Loaded projector from %s.", path)

    def encode_graph(self, data):
        r"""
        Encodes the graph into a single vector.

        Args:
            data (Batch): A torch_geometric Batch containing at least 'x', 'edge_index', and 'batch'.

        Returns:
            torch.Tensor: The encoded graph representation.
        """
        raise NotImplementedError

    def forward(self, data):
        r"""
        Forward pass of the model.

        Expected keys in the batch:
            - question: List[str]
            - x: torch.Tensor (node features)
            - edge_index: torch.Tensor
            - batch: torch.Tensor (node-to-graph mapping)
            - label: List[str]
            - node_id (optional): List[int]
            - context (optional): Dict[str, str]

        Args:
            data (Batch): A Batch object containing all necessary inputs.

        Returns:
            The model loss (or other training signal).
        """
        raise NotImplementedError

    def inference(
        self, data, max_out_tokens: int, graph_data=None, modifier: Modifier = None
    ):
        r"""
        Inference pass of the model.

        Expected keys in the batch:
            - question: List[str]
            - x: torch.Tensor (node features)
            - edge_index: torch.Tensor
            - batch: torch.Tensor (node-to-graph mapping)
            - node_id (optional): List[int]
            - context (optional): Dict[str, str]

        Args:
            data (Batch): A Batch object containing the inference inputs.
            max_out_tokens (int): The maximum number of tokens to generate.

        Returns:
            The decoded output from the language model.
        """
        raise NotImplementedError
