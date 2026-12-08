"""Run Method 1 v1.1 on the Method 2 v2.1 loss on a single 3090."""

from run_m2_v2_cb_w02_l025_3090 import main


if __name__ == "__main__":
    main(ans_class_weight_mode="inv_sqrt", use_method1=True, method1_v11=True)
