import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

        self.seq_len = 500
        self.pred_len = 500 
        self.enc_in = 4
        self.d_model = 128
        self.fs = 100
        self.model_type = 'mlp'
        assert self.model_type in ['mlp', 'linear']

        self.num_conv_kernels = 64

        bpm_range_start = 110
        bpm_range_end = 171
        bpm_range_step = 10

        self.periods = [int(self.fs / bpm * 60) for bpm in range(bpm_range_start, bpm_range_end, bpm_range_step)]
        print(f"Model initialized with kernel periods derived from BPM range: {bpm_range_start}-{bpm_range_end-1} bpm (step {bpm_range_step})")
        print(f"Generated periods (kernel sizes): {self.periods}")

        self.conv_layers = nn.ModuleList([
            nn.Conv1d(
                in_channels=4,
                out_channels=self.num_conv_kernels,
                kernel_size=1 + 2 * (p // 2),
                stride=1,
                padding=p // 2,
                padding_mode="zeros",
                bias=False
            ) for p in self.periods
        ])

        input_channels = len(self.periods) * self.num_conv_kernels
        self.mlp = nn.Sequential(
            nn.Linear(input_channels, self.d_model),
            nn.ReLU(),
            nn.Linear(self.d_model, self.d_model // 2),
            nn.ReLU(),
            nn.Linear(self.d_model // 2, 1)
        )

    def forward(self, x):
        B = x.shape[0]
        S = self.seq_len

        seq_mean = x.mean(dim=1, keepdim=True)
        seq_std = x.std(dim=1, keepdim=True, unbiased=False)
        
        x = (x - seq_mean) / (seq_std + 1e-5)
        
        x = x.permute(0, 2, 1)

        conv_outputs = []
        for conv in self.conv_layers:
            out = conv(x)
            conv_outputs.append(out)
        x = torch.cat(conv_outputs, dim=1)

        x = x.permute(0, 2, 1)

        y = self.mlp(x).squeeze(-1)

        return y
