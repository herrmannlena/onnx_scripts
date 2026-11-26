import argparse
import torch
import torch.nn as nn
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../')))

#from gatr import GATr, SelfAttentionConfig, MLPConfig
#from gatr.interface import embed_point, embed_scalar
from src.models.Gatr_pf_e_noise_onnx import ExampleWrapper  # <-- your wrapper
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

        # Matches charged Python implementation:
        # recovered_E = x_global_features[:, 6] / x_global_features[:, 3]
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
        hit_type,           # [N], already argmax class 0..3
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




def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ckpt",
        help="Path to Lightning checkpoint of ExampleWrapper",
        default="models/_epoch=2_step=24000.ckpt"
    )
    parser.add_argument(
        "--output",
        default="/gpfs/projects/ehpc399/lena/HitPF_onnx/onnx_scripts/output/energy_correction_paper.onnx",
        help="Output ONNX file",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=10,
        help="Dummy batch size for export",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=17,
        help="ONNX opset version",
    )
    parser.add_argument(
        "--correction",
        type=bool,
        default=True,
        help="Train correction only",
    )
    parser.add_argument(
        "--ckpt-neutral",
        default = "",
        help="Path to a DNN model regressing neutral energy and p",
    )

    parser.add_argument(
        "--ckpt-charged",
        default = "",
        help="Path to a DNN model regressing charged energy and p",
    )

    parser.add_argument(
        "--add-track-chis",
        type=bool,
        default=True,
        help="add the chi squared of the tracks to the node features",
    )

    parser.add_argument(
        "--PID-4-class",
        type=bool,
        default=True,
        help="Classify into electron, CH, NH, gamma - both for charged and neutral. Also adds a muon class if config.muons == true.",
    )

    parser.add_argument(
        "--classify-pid-charged",
        default="",
        type=str,
        help="Comma-separated list of possible PIDs to regress. Others will be put into a separate class.",
    )

    parser.add_argument(
        "--classify-pid-neutral",
        default="",
        type=str,
        help="Comma-separated list of possible PIDs to regress. Others will be put into a separate class.",
    )

    parser.add_argument(
        "--restrict_PID_charge",
        default=False,
        action="store_true",
        help="If turned on, it will only classify clusters with a track into charged particles and clusters without a track into neutral particles.",
    )

    parser.add_argument(
        "--separate-PID-GATr",
        default=False,
        action="store_true",
        help="Use a separate GATr for PID. Otherwise, the GATr is shared with energy correction.",
    )

    parser.add_argument(
        "--n-layers-PID-head",
        default=1,
        type=int,
        help="Number of layers in the PID head. Default: just one linear probe",
    )

    parser.add_argument(
        "--predict",
        action="store_true",
        default=False,
        help="run prediction instead of training",
    )

  



    device = torch.device("cpu")
    args = parser.parse_args()

    args.is_muons = True
    args.regress_pos = True
    args.regress_unit_p = True

    # ----- 2. Load the Lightning model wrapper -----
    model = ExampleWrapper.load_from_checkpoint(
        args.ckpt,
        args=args,
        dev=device,
        map_location=device,
        strict=False,  # like in load_test_model
    )
    model.eval()


    if not args.correction:
        raise RuntimeError("args.correction must be True to have energy_correction.")

    # ----- 3. Get the neutral energy-correction Net head -----
    net_charged = model.ec_model_wrapper_charged
    full_charged = FullEnergyCorrectionChargedPID(net_charged).eval()

    net_neutral = model.ec_model_wrapper_neutral
    full_neutral = FullEnergyCorrectionNeutral(net_neutral).eval()

   # Dummy shapes
    N = 100   # hits
    B = 1    # clusters // I pass one cluster


    dummy_inputs = (
    torch.randn(N, 3),          # hits_points
    torch.randint(0, 4, (N,)),  # hit_type
    torch.rand(N),              # p
    torch.rand(N),              # e
    torch.randn(1, 16),         # x_global_features
)




    # ----- 6. Export to ONNX -----
    torch.onnx.export(
        full_neutral,
        dummy_inputs,
        args.output.replace(".onnx", "_neutral.onnx"),
         input_names=[
        "hits_points",
        "hit_type",
        "p",
        "e",
        "x_global_features",],
        output_names=[
        "energy",
        "neutral_pid_logits",
        ],
        #opset_version=args.opset,
        opset_version=args.opset,
        do_constant_folding=True,
        dynamic_axes={
        "hits_points": {0: "N"},
        "hit_type": {0: "N"},
        "p": {0: "N"},
        "e": {0: "N"},
        "energy": {0: "B"},
        "neutral_pid_logits": {0: "B"},
        },
        verbose=True,
    )

    print("Exported neutral EC head to:", args.output)

    # export charged bit to different
    dummy_charged_inputs = (
    torch.randn(N, 3),          # hits_points
    torch.randint(0, 4, (N,)),  # hit_type
    torch.rand(N),              # p
    torch.rand(N),              # e
    torch.randn(1, 16),         # x_global_features
    )

    torch.onnx.export(
        full_charged,
        dummy_charged_inputs,
        args.output.replace(".onnx", "_charged_pid.onnx"),
        input_names=[
            "hits_points",
            "hit_type",
            "p",
            "e",
            "x_global_features",
        ],
        output_names=["charged_pid_logits"],
        opset_version=args.opset,
        do_constant_folding=True,
        dynamic_axes={
            "hits_points": {0: "N"},
            "hit_type": {0: "N"},
            "p": {0: "N"},
            "e": {0: "N"},
            "charged_pid_logits": {0: "B"},
        },
        verbose=True,
    )



if __name__ == "__main__":
    main()
