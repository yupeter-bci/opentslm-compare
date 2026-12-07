"""Run the single-GPU Method 1 architecture on the Method 2 v2.1 loss."""

from run_m2_v2_cb_w02_l025_3090 import main


if __name__ == "__main__":
    main(ans_class_weight_mode="inv_sqrt", use_method1=True)
