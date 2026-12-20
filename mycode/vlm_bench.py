"""Step-0 benchmark for the RUA-style agent: Qwen2.5-VL-3B latency + JSON/grounding on a warped frame."""

import argparse
import time

import torch
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

MODEL_PATH = "/home/s10orin/models/Qwen2.5-VL-3B-Instruct"
DEFAULT_IMG = "/tmp/f5_000.jpg"

PLAN_PROMPT = (
    "You control a 6-DOF robot arm with a parallel gripper above a table, viewing a top-down warped 640x480 image. "
    "Available primitives: ground(query), move_pose(xy_from_ground, height_m, relative_to_ground), "
    "move_delta(dx_m, dy_m, dz_m), set_gripper(state=open|close), finish(). "
    "Task: pick up the orange cube and place it on the silver object. "
    "Reply with ONLY a JSON object {\"plan\": [ ... ]} using at most 8 primitives. "
    "Never output pixel coordinates or joint angles; refer to objects only via ground(query)."
)

GROUND_PROMPT = (
    "Locate the orange cube in this 640x480 image. "
    "Reply with ONLY a JSON object {\"label\": \"orange cube\", \"bbox\": [x1, y1, x2, y2]} in pixel coordinates."
)

SILVER_PROMPT = (
    "Locate the silver object in this 640x480 image. "
    "Reply with ONLY a JSON object {\"label\": \"silver object\", \"bbox\": [x1, y1, x2, y2]} in pixel coordinates, "
    "or {\"label\": \"silver object\", \"bbox\": null} if it is not visible."
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img", default=DEFAULT_IMG)
    ap.add_argument("--max-new", type=int, default=256)
    args = ap.parse_args()

    t0 = time.time()
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL_PATH, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    processor = AutoProcessor.from_pretrained(MODEL_PATH)
    print("LOAD_TIME %.1fs" % (time.time() - t0), flush=True)
    print("MEM_GB %.1f" % (torch.cuda.memory_allocated() / 1e9), flush=True)

    image = Image.open(args.img).convert("RGB")
    print("IMAGE", args.img, image.size, flush=True)

    def ask(name, prompt):
        messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(text=[text], images=image_inputs, videos=video_inputs, return_tensors="pt").to("cuda")
        t = time.time()
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=args.max_new, do_sample=False)
        dt = time.time() - t
        n_in = inputs["input_ids"].shape[1]
        n_out = out.shape[1] - n_in
        resp = processor.batch_decode(out[:, n_in:], skip_special_tokens=True)[0]
        print("%s in_tok=%d out_tok=%d time=%.2fs (%.1f tok/s)" % (name, n_in, n_out, dt, n_out / max(dt, 1e-6)), flush=True)
        print(resp.strip(), flush=True)
        return dt

    ask("WARMUP", "Describe this image in one sentence.")
    for name, prompt in [("PLAN", PLAN_PROMPT), ("GROUND_CUBE", GROUND_PROMPT), ("GROUND_SILVER", SILVER_PROMPT)]:
        ask(name, prompt)
        ask(name + "_2", prompt)


if __name__ == "__main__":
    main()
