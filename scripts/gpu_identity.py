#!/usr/bin/env python3
# WSLから見えているGPUのPCI bus id / UUID / 空きVRAMを特定（Windows側と突合するため）
import torch
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    free, total = torch.cuda.mem_get_info(i)
    print(f"cuda:{i}")
    print(f"  name      : {p.name}")
    print(f"  pci_bus_id: {p.pci_bus_id}")
    print(f"  uuid      : {p.uuid}")
    print(f"  free/total: {free/1e9:.1f} / {total/1e9:.1f} GB")
