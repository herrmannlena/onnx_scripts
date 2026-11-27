import argparse
import os
import sys
import numpy as np
import torch
import torch.nn as nn
import onnxruntime as ort

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../")))

from src.models.Gatr_pf_e_noise_onnx import ExampleWrapper
from src.gatr_v111.interface.scalar import embed_scalar
from src.gatr_v111.interface.point import embed_point


class FullEnergyCorrectionChargedPID(nn.Module):
    def __init__(self, ec_wrapper_charged):
        super().__init__()
        self.gatr = ec_wrapper_charged.gatr
        self.PID_head = ec_wrapper_charged.PID_head

    def forward(
        self,
        hits_points,        # [N, 3]
        hit_type,           # [N]
        p,                  # [N]
        e,                  # [N]
        x_global_features,  # [1, 16]
    ):
        hit_type = hit_type.view(-1, 1).to(hits_points.dtype)

        embedded_inputs = embed_point(hits_points) + embed_scalar(hit_type)
        embedded_inputs = embedded_inputs.unsqueeze(-2)

        extra_scalars = torch.cat(
            [p.view(-1, 1), e.view(-1, 1)],
            dim=1,
        )

        embedded_outputs, _ = self.gatr(
            embedded_inputs,
            scalars=extra_scalars,
        )

        embedded_outputs_per_batch = embedded_outputs[:, 0, :].sum(
            dim=0,
            keepdim=True,
        )

        recovered_E = x_global_features[:, 6] / x_global_features[:, 3].clamp_min(1e-12)

        charged_global_features = torch.cat(
            [x_global_features, recovered_E.view(-1, 1)],
            dim=1,
        )

        model_x = torch.cat(
            [charged_global_features, embedded_outputs_per_batch],
            dim=1,
        )

        charged_pid_logits = self.PID_head(model_x)

        return charged_pid_logits


class FullEnergyCorrectionNeutral(nn.Module):
    def __init__(self, ec_wrapper_neutral):
        super().__init__()
        self.gatr = ec_wrapper_neutral.gatr
        self.gatr_pid = ec_wrapper_neutral.gatr_pid
        self.model = ec_wrapper_neutral.model
        self.pid_channels = ec_wrapper_neutral.pid_channels
        self.PID_head = ec_wrapper_neutral.PID_head

    def forward(
        self,
        hits_points,        # [N, 3]
        hit_type,           # [N]
        p,                  # [N]
        e,                  # [N]
        x_global_features,  # [1, 16]
    ):
        hit_type = hit_type.view(-1, 1).to(hits_points.dtype)

        embedded_inputs = embed_point(hits_points) + embed_scalar(hit_type)
        embedded_inputs = embedded_inputs.unsqueeze(-2)

        extra_scalars = torch.cat(
            [p.view(-1, 1), e.view(-1, 1)],
            dim=1,
        )

        embedded_outputs, _ = self.gatr(
            embedded_inputs,
            scalars=extra_scalars,
        )

        embedded_outputs_per_batch = embedded_outputs[:, 0, :].sum(
            dim=0,
            keepdim=True,
        )

        model_x = torch.cat(
            [x_global_features, embedded_outputs_per_batch],
            dim=1,
        )

        embedded_outputs_pid, _ = self.gatr_pid(
            embedded_inputs,
            scalars=extra_scalars,
        )

        embedded_outputs_per_batch_pid = embedded_outputs_pid[:, 0, :].sum(
            dim=0,
            keepdim=True,
        )

        model_x_pid = torch.cat(
            [x_global_features, embedded_outputs_per_batch_pid],
            dim=1,
        )

        energy = self.model(model_x)[:, 0]
        pid_logits = self.PID_head(model_x_pid)

        return energy, pid_logits


def to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return x


def print_comparison(name, torch_output, onnx_output, rtol, atol):
    torch_np = to_numpy(torch_output)
    onnx_np = to_numpy(onnx_output)

    print(f"\n{name}")
    print("-" * len(name))
    print("PyTorch type:", type(torch_output))
    print("ONNX type:", type(onnx_output))
    print("PyTorch shape:", torch_np.shape)
    print("ONNX shape:", onnx_np.shape)
    print("PyTorch dtype:", torch_np.dtype)
    print("ONNX dtype:", onnx_np.dtype)

    if torch_np.shape != onnx_np.shape:
        print("Shape mismatch!")
        return False

    abs_diff = np.abs(torch_np - onnx_np)
    max_abs_diff = abs_diff.max()
    mean_abs_diff = abs_diff.mean()

    close = np.allclose(torch_np, onnx_np, rtol=rtol, atol=atol)

    print("Max absolute difference:", max_abs_diff)
    print("Mean absolute difference:", mean_abs_diff)
    print(f"All close with rtol={rtol}, atol={atol}:", close)

    return close


def run_onnx_session(onnx_path, input_dict):
    sess_options = ort.SessionOptions()
    sess_options.log_severity_level = 3

    session = ort.InferenceSession(
        onnx_path,
        sess_options=sess_options,
        providers=["CPUExecutionProvider"],
    )

    print(f"\nLoaded ONNX model: {onnx_path}")
    print("ONNX inputs:")
    for inp in session.get_inputs():
        print(f"  {inp.name}: shape={inp.shape}, type={inp.type}")

    print("ONNX outputs:")
    for out in session.get_outputs():
        print(f"  {out.name}: shape={out.shape}, type={out.type}")

    required_input_names = [inp.name for inp in session.get_inputs()]

    ort_inputs = {}
    for name in required_input_names:
        if name not in input_dict:
            raise RuntimeError(
                f"ONNX model expects input '{name}', but it was not provided. "
                f"Available inputs are: {list(input_dict.keys())}"
            )
        ort_inputs[name] = input_dict[name]

    outputs = session.run(None, ort_inputs)
    return outputs


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--ckpt",
        default="models/_epoch=2_step=24000.ckpt",
        help="Path to Lightning checkpoint of ExampleWrapper",
    )

    parser.add_argument(
        "--neutral-onnx",
        default="/home/lherrman/onnx_regression/output/regression_ild_neutral.onnx",
        help="Path to neutral ONNX model",
    )

    parser.add_argument(
        "--charged-onnx",
        default="/home/lherrman/onnx_regression/output/regression_ild_charged_pid.onnx",
        help="Path to charged PID ONNX model",
    )

    parser.add_argument(
        "--n-hits",
        type=int,
        default=100,
        help="Number of dummy hits",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )

    parser.add_argument(
        "--rtol",
        type=float,
        default=1e-4,
        help="Relative tolerance for np.allclose",
    )

    parser.add_argument(
        "--atol",
        type=float,
        default=1e-5,
        help="Absolute tolerance for np.allclose",
    )

    parser.add_argument(
        "--save-outputs",
        action="store_true",
        help="Save PyTorch and ONNX outputs as .npy files",
    )

    # These are needed because ExampleWrapper.load_from_checkpoint expects them.
    parser.add_argument("--correction", type=bool, default=True)
    parser.add_argument("--ckpt-neutral", default="")
    parser.add_argument("--ckpt-charged", default="")
    parser.add_argument("--add-track-chis", type=bool, default=True)
    parser.add_argument("--PID-4-class", type=bool, default=True)
    parser.add_argument("--classify-pid-charged", default="", type=str)
    parser.add_argument("--classify-pid-neutral", default="", type=str)
    parser.add_argument("--restrict_PID_charge", default=False, action="store_true")
    parser.add_argument("--separate-PID-GATr", default=False, action="store_true")
    parser.add_argument("--n-layers-PID-head", default=1, type=int)
    parser.add_argument("--predict", action="store_true", default=False)

    args = parser.parse_args()

    device = torch.device("cpu")

    args.is_muons = True
    args.regress_pos = True
    args.regress_unit_p = True

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    N = args.n_hits

    hits_points = torch.randn(N, 3, dtype=torch.float32, device=device)
    hit_type = torch.randint(0, 4, (N,), dtype=torch.int64, device=device)
    p = torch.rand(N, dtype=torch.float32, device=device)
    e = torch.rand(N, dtype=torch.float32, device=device)

    x_global_features = torch.randn(1, 16, dtype=torch.float32, device=device)

    # Avoid pathological division in recovered_E:
    # recovered_E = x_global_features[:, 6] / x_global_features[:, 3]
    x_global_features[:, 3] = x_global_features[:, 3].abs() + 0.1

    print("\nLoading PyTorch checkpoint:")
    print(args.ckpt)

    model = ExampleWrapper.load_from_checkpoint(
        args.ckpt,
        args=args,
        dev=device,
        map_location=device,
        strict=False,
    )
    model.eval()

    full_charged = FullEnergyCorrectionChargedPID(
        model.ec_model_wrapper_charged
    ).eval()

    full_neutral = FullEnergyCorrectionNeutral(
        model.ec_model_wrapper_neutral
    ).eval()

    with torch.no_grad():
        torch_neutral_energy, torch_neutral_pid_logits = full_neutral(
            hits_points,
            hit_type,
            p,
            e,
            x_global_features,
        )

        torch_charged_pid_logits = full_charged(
            hits_points,
            hit_type,
            p,
            e,
            x_global_features,
        )

    input_dict = {
        "hits_points": hits_points.cpu().numpy().astype(np.float32),
        "hit_type": hit_type.cpu().numpy().astype(np.int64),
        "p": p.cpu().numpy().astype(np.float32),
        "e": e.cpu().numpy().astype(np.float32),
        "x_global_features": x_global_features.cpu().numpy().astype(np.float32),
    }

    neutral_outputs = run_onnx_session(args.neutral_onnx, input_dict)

    if len(neutral_outputs) != 2:
        raise RuntimeError(
            f"Expected neutral ONNX model to return 2 outputs, "
            f"but got {len(neutral_outputs)}."
        )

    onnx_neutral_energy = neutral_outputs[0]
    onnx_neutral_pid_logits = neutral_outputs[1]

    charged_outputs = run_onnx_session(args.charged_onnx, input_dict)

    if len(charged_outputs) != 1:
        raise RuntimeError(
            f"Expected charged ONNX model to return 1 output, "
            f"but got {len(charged_outputs)}."
        )

    onnx_charged_pid_logits = charged_outputs[0]

    ok_energy = print_comparison(
        "Neutral energy",
        torch_neutral_energy,
        onnx_neutral_energy,
        args.rtol,
        args.atol,
    )

    ok_neutral_pid = print_comparison(
        "Neutral PID logits",
        torch_neutral_pid_logits,
        onnx_neutral_pid_logits,
        args.rtol,
        args.atol,
    )

    ok_charged_pid = print_comparison(
        "Charged PID logits",
        torch_charged_pid_logits,
        onnx_charged_pid_logits,
        args.rtol,
        args.atol,
    )

    if args.save_outputs:
        os.makedirs("output", exist_ok=True)

        np.save("output/torch_neutral_energy.npy", to_numpy(torch_neutral_energy))
        np.save("output/onnx_neutral_energy.npy", onnx_neutral_energy)

        np.save("output/torch_neutral_pid_logits.npy", to_numpy(torch_neutral_pid_logits))
        np.save("output/onnx_neutral_pid_logits.npy", onnx_neutral_pid_logits)

        np.save("output/torch_charged_pid_logits.npy", to_numpy(torch_charged_pid_logits))
        np.save("output/onnx_charged_pid_logits.npy", onnx_charged_pid_logits)

        print("\nSaved outputs to ./output/")

    print("\nSummary")
    print("-------")
    print("Neutral energy close:", ok_energy)
    print("Neutral PID logits close:", ok_neutral_pid)
    print("Charged PID logits close:", ok_charged_pid)

    if ok_energy and ok_neutral_pid and ok_charged_pid:
        print("\nValidation passed.")
    else:
        print("\nValidation failed.")


if __name__ == "__main__":
    main()


    