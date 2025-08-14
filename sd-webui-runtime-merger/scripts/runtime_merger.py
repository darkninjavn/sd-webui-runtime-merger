import gradio as gr
import torch
import os
import json
from modules import scripts, shared, sd_models, sd_vae
from modules.ui_components import ToolButton
from safetensors.torch import save_file
import gc

# --- Constants ---
EXTENSION_DIR = scripts.basedir()
PRESETS_DIR = os.path.join(EXTENSION_DIR, "presets")
os.makedirs(PRESETS_DIR, exist_ok=True)
NUM_WEIGHTS = 26 # 1 BASE, 12 IN, 1 MID, 12 OUT

# --- Helper Functions ---
def get_preset_list():
    if not os.path.isdir(PRESETS_DIR): return []
    return sorted([f for f in os.listdir(PRESETS_DIR) if f.endswith(".txt")])

def get_block_key_and_alpha(key: str, weights_map: dict):
    base_alpha = weights_map.get('BASE', 0.5)
    if 'middle_block' in key: return weights_map.get('MID', base_alpha)
    
    keyword, block_type = (None, None)
    if 'input_blocks' in key: (keyword, block_type) = ('input_blocks.', 'IN')
    elif 'output_blocks' in key: (keyword, block_type) = ('output_blocks.', 'OUT')
    
    if keyword:
        try:
            part_index = key.find(keyword) + len(keyword)
            block_num_str = key[part_index:].split('.')[0]
            block_num = int(block_num_str)
            block_key = f'{block_type}{block_num:02d}'
            return weights_map.get(block_key, base_alpha)
        except (ValueError, IndexError): return base_alpha
    return base_alpha

class RuntimeBlockMerger(scripts.Script):
    # --- MODIFIED: We only need to store the original UNET, not the whole model ---
    original_unet_state_dict = None
    theta_b = None
    loaded_model_b_name = None
    
    def title(self):
        return "SD Runtime Block Merger"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    # --- Event Handler Methods (no changes) ---
    def load_model_b(self, model_b_name):
        if not model_b_name: return self.unload_model_b()
        if self.loaded_model_b_name == model_b_name:
            return gr.update(value=True), f"Model B '{model_b_name}' is already loaded."
        self.unload_model_b()
        model_b_info = sd_models.get_closet_checkpoint_match(model_b_name)
        if not model_b_info:
            self.unload_model_b(); return gr.update(value=False), f"Error: Could not find Model B '{model_b_name}'."
        try:
            RuntimeBlockMerger.theta_b = sd_models.read_state_dict(model_b_info.filename, map_location='cpu')
            RuntimeBlockMerger.loaded_model_b_name = model_b_name
            return gr.update(value=True), f"Successfully loaded Model B: '{model_b_name}'. Extension is now active."
        except Exception as e:
            self.unload_model_b(); return gr.update(value=False), f"Error loading Model B: {e}"

    def unload_model_b(self):
        if self.theta_b:
            RuntimeBlockMerger.theta_b = None
            RuntimeBlockMerger.loaded_model_b_name = None
            gc.collect(); torch.cuda.empty_cache()
            return gr.update(value=False), gr.update(value=""), "Model B unloaded. Extension disabled."
        return gr.update(value=False), gr.update(), "No Model B was loaded."

    def refresh_model_list(self):
        sd_models.list_models(); return gr.update(choices=sorted(list(sd_models.checkpoints_list.keys())))
    
    def update_string_from_sliders(self, *sliders):
        return gr.update(value=",".join(f"{v:g}" for v in sliders))

    def update_sliders_from_string(self, weight_string):
        try:
            parts = [p.strip() for p in weight_string.split(',')]
            if len(parts) != NUM_WEIGHTS: raise ValueError(f"Expected {NUM_WEIGHTS} values, but got {len(parts)}")
            values = [float(p) for p in parts]
            return [gr.update(value=v) for v in values]
        except Exception as e:
            print(f"Runtime Merger - Invalid weight string: {e}"); return [gr.update() for _ in range(NUM_WEIGHTS)]

    def save_string_preset(self, preset_name, weight_string):
        if not preset_name: return gr.update(info="Preset name cannot be empty.")
        if not weight_string: return gr.update(info="Weight string is empty, cannot save.")
        filepath = os.path.join(PRESETS_DIR, f"{preset_name}.txt")
        with open(filepath, 'w', encoding='utf-8') as f: f.write(weight_string)
        return gr.update(choices=get_preset_list(), value=f"{preset_name}.txt")

    def load_string_preset(self, preset_filename):
        if not preset_filename: return [gr.update() for _ in range(NUM_WEIGHTS + 1)]
        filepath = os.path.join(PRESETS_DIR, preset_filename)
        try:
            with open(filepath, 'r', encoding='utf-8') as f: weight_string = f.read().strip()
            slider_updates = self.update_sliders_from_string(weight_string)
            return [gr.update(value=weight_string)] + slider_updates
        except Exception as e:
            print(f"Runtime Merger - Error loading preset '{preset_filename}': {e}"); return [gr.update() for _ in range(NUM_WEIGHTS + 1)]

    def bake_model(self, output_filename, vae_name, save_format, save_fp16, prune_model, weight_string, *sliders):
        # This function logic is already robust and does not need changes.
        if self.theta_b is None or not self.loaded_model_b_name:
            return "Error: Model B is not loaded. Please select a model to bake."
        if not output_filename:
            return "Output Filename is required for baking."
        
        print("Baking started... This may take a moment.")
        model_a_info = shared.sd_model.sd_checkpoint_info
        model_b_info = sd_models.get_closet_checkpoint_match(self.loaded_model_b_name)
        
        print(f"Reading Model A [{model_a_info.name}] from disk...")
        theta_a = sd_models.read_state_dict(model_a_info.filename, map_location='cpu')
        
        baked_theta = {}
        
        weights_map = {"BASE": sliders[0], "MID": sliders[13]}
        for i in range(12): weights_map[f'IN{i:02d}'] = sliders[i+1]
        for i in range(12): weights_map[f'OUT{i:02d}'] = sliders[i+14]

        print("Merging UNET blocks...")
        for key, tensor_a in theta_a.items():
            if key.startswith('model.diffusion_model.') and key in self.theta_b:
                alpha = get_block_key_and_alpha(key, weights_map)
                if alpha > 0:
                    tensor_b = self.theta_b[key]
                    merged_tensor_fp32 = torch.lerp(tensor_a.to(torch.float32), tensor_b.to(torch.float32), alpha)
                    baked_theta[key] = merged_tensor_fp32
                else:
                    baked_theta[key] = tensor_a
            else:
                baked_theta[key] = tensor_a

        if vae_name and vae_name != "None":
            vae_path = sd_vae.vae_dict.get(vae_name)
            if vae_path:
                print(f"Baking VAE: {vae_name}")
                vae_sd = sd_models.read_state_dict(vae_path, map_location='cpu')
                for k, v in vae_sd.items():
                    key_with_prefix = f"first_stage_model.{k}" if not k.startswith("first_stage_model.") else k
                    baked_theta[key_with_prefix] = v

        theta_to_save = baked_theta
        
        if prune_model:
            print("Pruning model (removing EMA weights)...")
            pruned_theta = {k: v for k, v in theta_to_save.items() if ".ema." not in k}
            theta_to_save = pruned_theta
        
        if save_fp16:
            print("Converting to float16 precision...")
            fp16_theta = {}
            for k, v in theta_to_save.items():
                if isinstance(v, torch.Tensor) and v.is_floating_point():
                    fp16_theta[k] = v.to(torch.float16)
                else:
                    fp16_theta[k] = v
            theta_to_save = fp16_theta

        if not output_filename.lower().endswith(('.safetensors', '.ckpt')):
             output_filename += f".{save_format}"
        output_path = os.path.join(sd_models.model_path, output_filename)
        
        print(f"Saving final model to: {output_path}")
        if save_format == 'safetensors':
            save_file({k: v.clone() for k, v in theta_to_save.items()}, output_path)
        else:
            torch.save(theta_to_save, output_path)

        del theta_a, baked_theta, theta_to_save; gc.collect(); torch.cuda.empty_cache()

        preset_path = os.path.splitext(output_path)[0] + ".txt"
        bake_info = f"# Merge recipe for {output_filename}\n" \
                    f"model_a: {model_a_info.name}\n" \
                    f"model_b: {model_b_info.name}\n" \
                    f"vae_baked: {vae_name}\n" \
                    f"save_format: {save_format}\n" \
                    f"save_fp16: {save_fp16}\n" \
                    f"prune_model: {prune_model}\n" \
                    f"weights: {weight_string}\n"
        with open(preset_path, 'w', encoding='utf-8') as f: f.write(bake_info)
        self.refresh_model_list()
        return f"Successfully baked model and recipe to '{output_filename}'"

    def ui(self, is_img2img):
        # UI function does not need changes.
        with gr.Accordion(self.title(), open=False):
            checkpoints_list = sorted(list(sd_models.checkpoints_list.keys()))
            vae_list = ["None"] + sorted(list(sd_vae.vae_dict.keys()))
            enabled = gr.Checkbox(label="Enable Runtime Block Merger", value=False, interactive=False)
            with gr.Row(equal_height=True):
                model_b = gr.Dropdown(checkpoints_list, label="Model B (Select to load & enable)", scale=4)
                unload_btn = ToolButton(value="🗑️", tooltip="Unload Model B", scale=1)
                refresh_models_btn = ToolButton(value="🔄", tooltip="Refresh Model B list", scale=1)
            status_box = gr.Textbox(label="Status", interactive=False, lines=1, placeholder="Select a Model B to begin...")
            gr.Markdown("---")
            gr.Markdown("### Block Weights (0 = Current Model, 1 = Model B)")
            base_alpha = gr.Slider(minimum=0.0, maximum=1.0, step=0.01, label="BASE", value=0.5)
            sliders_in, sliders_out = [], []
            with gr.Group():
                for i in range(3):
                    with gr.Row():
                        for j in range(4): sliders_in.append(gr.Slider(minimum=0.0, maximum=1.0, step=0.01, label=f"IN{i*4+j:02d}", value=0.5))
            with gr.Group():
                with gr.Row(): slider_mid = gr.Slider(minimum=0.0, maximum=1.0, step=0.01, label="MID", value=0.5)
            with gr.Group():
                for i in range(3):
                    with gr.Row():
                        for j in range(4): sliders_out.append(gr.Slider(minimum=0.0, maximum=1.0, step=0.01, label=f"OUT{i*4+j:02d}", value=0.5))
            all_sliders = [base_alpha] + sliders_in + [slider_mid] + sliders_out
            with gr.Row(equal_height=True):
                weights_string_box = gr.Textbox(label="Weight String", placeholder="Paste 26 comma-separated values here")
                apply_string_btn = ToolButton(value="↙️", tooltip="Apply string to sliders")
            
            with gr.Tab("Bake & Presets"):
                with gr.Row():
                    with gr.Column(scale=2):
                        gr.Markdown("#### Bake Final Model")
                        bake_filename = gr.Textbox(label="Output Filename")
                        bake_vae = gr.Dropdown(vae_list, label="Bake VAE (Optional)")
                        with gr.Group():
                            gr.Markdown("Save Options")
                            save_format = gr.Dropdown(['safetensors', 'ckpt'], value='safetensors', label="Save Format")
                            save_fp16 = gr.Checkbox(value=True, label="Save as FP16 (smaller file)")
                            prune_model = gr.Checkbox(value=True, label="Prune Model (remove EMA)")
                        bake_button = gr.Button("Bake and Save", variant='primary')
                    with gr.Column(scale=2):
                        gr.Markdown("#### Save/Load Presets")
                        new_preset_name = gr.Textbox(label="Preset Name")
                        save_preset_btn = gr.Button("Save Current Weights as Preset")
                        with gr.Row(equal_height=True):
                            preset_dropdown = gr.Dropdown(get_preset_list(), label="Select Preset", scale=4)
                            load_preset_btn = gr.Button("Load", scale=1, min_width=50)
                            refresh_presets_btn = ToolButton(value="🔄", tooltip="Refresh preset list", scale=1)
            
            model_b.change(fn=self.load_model_b, inputs=[model_b], outputs=[enabled, status_box])
            unload_btn.click(fn=self.unload_model_b, inputs=None, outputs=[enabled, model_b, status_box])
            refresh_models_btn.click(fn=self.refresh_model_list, inputs=None, outputs=[model_b])
            apply_string_btn.click(fn=self.update_sliders_from_string, inputs=[weights_string_box], outputs=all_sliders)
            for slider in all_sliders:
                slider.release(fn=self.update_string_from_sliders, inputs=all_sliders, outputs=[weights_string_box])
            
            refresh_presets_btn.click(fn=lambda: gr.update(choices=get_preset_list()), inputs=None, outputs=[preset_dropdown])
            save_preset_btn.click(fn=self.save_string_preset, inputs=[new_preset_name, weights_string_box], outputs=[preset_dropdown])
            load_preset_btn.click(fn=self.load_string_preset, inputs=[preset_dropdown], outputs=[weights_string_box] + all_sliders)
            bake_button.click(fn=self.bake_model, inputs=[bake_filename, bake_vae, save_format, save_fp16, prune_model, weights_string_box] + all_sliders, outputs=[status_box])

        return [enabled] + all_sliders

    # --- MODIFIED Backend Hooks ---
    def process_before_every_sampling(self, p, *script_args, **kwargs):
        enabled, *sliders = script_args
        if not enabled or self.theta_b is None:
            if self.original_unet_state_dict: self.postprocess(p, None, *script_args, **kwargs)
            return

        if self.original_unet_state_dict is None:
            # Only save the UNET part of the state dict
            print("Runtime Merger: Caching original UNET state.")
            self.original_unet_state_dict = {
                k: v.clone() for k, v in shared.sd_model.state_dict().items() if k.startswith('model.diffusion_model.')
            }
        
        # We need the full state dict for merging, but we only store the UNET part for restoration.
        full_original_state_dict = shared.sd_model.state_dict()
        merged_sd = full_original_state_dict.copy()

        weights_map = {"BASE": sliders[0], "MID": sliders[13]}
        for i in range(12): weights_map[f'IN{i:02d}'] = sliders[i+1]
        for i in range(12): weights_map[f'OUT{i:02d}'] = sliders[i+14]
        
        for key, tensor_a in full_original_state_dict.items():
            if key in self.theta_b and key.startswith('model.diffusion_model.') and tensor_a.shape == self.theta_b[key].shape:
                alpha = get_block_key_and_alpha(key, weights_map)
                if alpha == 0.0: continue
                tensor_b_dev = self.theta_b[key].to(tensor_a.device, dtype=tensor_a.dtype)
                if alpha == 1.0: merged_sd[key] = tensor_b_dev
                else: merged_sd[key] = torch.lerp(tensor_a.to(torch.float32), tensor_b_dev.to(torch.float32), alpha).to(tensor_a.dtype)
        
        shared.sd_model.load_state_dict(merged_sd, strict=False)
        p.extra_generation_params['Runtime Merger'] = f"A={shared.sd_model.sd_checkpoint_info.model_name}, B={self.loaded_model_b_name}"

    def postprocess(self, p, processed, *args, **kwargs):
        if self.original_unet_state_dict:
            print("Runtime Merger: Restoring original UNET state...")
            # Restore ONLY the UNET part, leaving other buffers (like alphas_cumprod) untouched.
            # strict=False is crucial here.
            shared.sd_model.load_state_dict(self.original_unet_state_dict, strict=False)
            self.original_unet_state_dict = None
            gc.collect(); torch.cuda.empty_cache()