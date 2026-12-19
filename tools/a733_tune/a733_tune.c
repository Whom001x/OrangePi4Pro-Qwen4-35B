#include <linux/module.h>
#include <linux/kernel.h>
#include <linux/init.h>
#include <linux/of.h>
#include <linux/of_platform.h>
#include <linux/clk.h>
#include <linux/cpu.h>
#include <linux/pm_opp.h>
#include <linux/proc_fs.h>
#include <linux/seq_file.h>
#include <linux/io.h>
#include <linux/iopoll.h>
#include <linux/regulator/consumer.h>
#include <linux/delay.h>
#include <linux/uaccess.h>

static unsigned int cpub_mhz = 0; module_param(cpub_mhz, uint, 0444);
static unsigned int cpub_mv  = 0; module_param(cpub_mv,  uint, 0444);
static unsigned int cpul_mhz = 0; module_param(cpul_mhz, uint, 0444);
static unsigned int cpul_mv  = 0; module_param(cpul_mv,  uint, 0444);
static unsigned int dsu_mhz  = 0; module_param(dsu_mhz,  uint, 0444);
static unsigned int gpu_mhz  = 0; module_param(gpu_mhz,  uint, 0444);
static unsigned int gpu_mv   = 0; module_param(gpu_mv,   uint, 0444);
static unsigned int mbus_ddr_div = 0; module_param(mbus_ddr_div, uint, 0444);

#define CPUPLL_PHYS_BASE  0x08870000UL
#define CPUPLL_SIZE       0x3040UL
#define PLL_CPU_L_OFF     0x1000UL
#define PLL_CPU_B_OFF     0x2000UL
#define PLL_CPU_DSU_OFF   0x3000UL
#define CPU_L_MUX_OFF     0x101cUL
#define CPU_B_MUX_OFF     0x201cUL
#define CPU_DSU_MUX_OFF   0x301cUL
#define PLL_CLEAR_BIT     BIT(26)
#define PLL_LOCK_BIT      BIT(28)

static struct clk *g_cpub, *g_cpul, *g_dsu, *g_ddr, *g_npu, *g_pll_npu, *g_peri800, *g_peri600, *g_gpu, *g_nsi, *g_mbus;
static struct proc_dir_entry *g_proc, *g_ctrl;
static void __iomem *g_cpupll;
static struct device *g_dev_b, *g_dev_l;
static struct platform_device *g_gpu_pdev;
static unsigned int g_toggle_b = 0, g_toggle_l = 0, g_toggle_g = 0;

static unsigned long rate_mhz(struct clk *c) {
    return (c && !IS_ERR(c)) ? (clk_get_rate(c) / 1000000UL) : 0;
}

static int read_rail_uv(struct device *dev, const char *supply) {
    struct regulator *reg = regulator_get_optional(dev, supply);
    int uv;
    if (IS_ERR(reg)) return -1;
    uv = regulator_get_voltage(reg);
    regulator_put(reg);
    return uv;
}

/* Safely update a cluster's OWN OPP voltage and verify rail readback! */
static int set_opp_volt(struct device *dev, const char *supply, unsigned long base_a,
                        unsigned long base_b, unsigned int *toggle, unsigned int mv,
                        unsigned int max_mv, const char *name)
{
    unsigned long target_hz = (*toggle & 1) ? base_a : base_b;
    unsigned long target_uv = (unsigned long)mv * 1000UL;
    int ret, cur_uv;
    if (mv < 800 || mv > max_mv) {
        pr_err("a733_tune: %s mv=%u out of safe cap [800..%u]\n", name, mv, max_mv);
        return -EINVAL;
    }
    (*toggle)++;
    dev_pm_opp_remove(dev, target_hz);
    ret = dev_pm_opp_add(dev, target_hz, target_uv);
    if (ret && ret != -EEXIST) {
        pr_err("a733_tune: %s dev_pm_opp_add(%lu, %u mV) failed: %d\n", name, target_hz/1000000UL, mv, ret);
        return ret;
    }
    ret = dev_pm_opp_set_rate(dev, target_hz);
    if (ret) {
        pr_err("a733_tune: %s dev_pm_opp_set_rate(%lu) failed: %d\n", name, target_hz/1000000UL, ret);
        return ret;
    }
    udelay(500);
    cur_uv = read_rail_uv(dev, supply);
    pr_info("a733_tune: %s opp=%lu MHz -> rail=%d uV (target %lu uV)\n",
            name, target_hz / 1000000UL, cur_uv, target_uv);
    if (cur_uv < (int)target_uv - 15000) {
        pr_err("a733_tune: %s HARD ABORT — rail only %d uV (< %lu uV)!\n", name, cur_uv, target_uv);
        return -EIO;
    }
    return 0;
}

/* Exact ccu_nkmp_set_rate sequence from bsp/drivers/clk/sunxi-ng/ccu_nkmp.c */
static int set_cpupll_raw(unsigned long pll_off, unsigned long mux_off,
                          unsigned int target_mhz, const char *name)
{
    u32 val, n, cur_p, cur_n;
    if (!g_cpupll || (target_mhz % 26 != 0)) return -EINVAL;
    n = target_mhz / 26;
    if (n < 30 || n > 104) return -EINVAL;
    val = readl(g_cpupll + pll_off);
    cur_n = (val >> 8) & 0xff;
    cur_p = (readl(g_cpupll + mux_off) >> 16) & 0x3;
    if (cur_p != 0) return -EINVAL;
    pr_info("a733_tune: %s PLL N=%u (%u MHz) -> N=%u (%u MHz)\n", name, cur_n, cur_n*26U, n, target_mhz);
    val &= ~(0xffU << 8);
    val |= (n << 8);
    writel(val, g_cpupll + pll_off);
    val |= PLL_CLEAR_BIT;
    writel(val, g_cpupll + pll_off);
    if (readl_relaxed_poll_timeout_atomic(g_cpupll + pll_off, val, !(val & PLL_CLEAR_BIT), 100, 10000))
        return -ETIMEDOUT;
    if (readl_relaxed_poll_timeout_atomic(g_cpupll + pll_off, val, (val & PLL_LOCK_BIT), 100, 70000))
        return -ETIMEDOUT;
    return 0;
}

static void apply_cmd(const char *cmd, unsigned int mhz, unsigned int mv)
{
    int ret;
    if (strcmp(cmd, "cpub") == 0) {
        if (!g_dev_b || mhz < 1800 || mhz > 2652) return;
        /* Always raise/commit voltage FIRST on safe <=2236 MHz OPP, THEN set PLL! */
        if (set_opp_volt(g_dev_b, "cpu", 2210000000UL, 2236000000UL, &g_toggle_b, mv, 1260, "A76") == 0)
            set_cpupll_raw(PLL_CPU_B_OFF, CPU_B_MUX_OFF, mhz, "A76");
    } else if (strcmp(cmd, "cpul") == 0) {
        if (!g_dev_l || mhz < 1400 || mhz > 2496) return;
        if (set_opp_volt(g_dev_l, "cpu", 2132000000UL, 2158000000UL, &g_toggle_l, mv, 1250, "A55") == 0)
            set_cpupll_raw(PLL_CPU_L_OFF, CPU_L_MUX_OFF, mhz, "A55");
    } else if (strcmp(cmd, "dsu") == 0) {
        if (mhz < 780 || mhz > 2184) return;
        if (mv >= 1000 && g_dev_l) {
            if (read_rail_uv(g_dev_l, "cpu") < (int)mv * 1000 - 15000) {
                pr_err("a733_tune: DSU HARD ABORT — raise A55/DSU rail first!\n");
                return;
            }
        }
        set_cpupll_raw(PLL_CPU_DSU_OFF, CPU_DSU_MUX_OFF, mhz, "DSU");
    } else if (strcmp(cmd, "gpu") == 0) {
        if (!g_gpu || IS_ERR(g_gpu) || !g_gpu_pdev || mhz < 600 || mhz > 1344) return;
        if (mv >= 800 && set_opp_volt(&g_gpu_pdev->dev, "gpu", 984000000UL, 1008000000UL, &g_toggle_g, mv, 1060, "GPU") != 0)
            return;
        ret = clk_set_rate(g_gpu, (unsigned long)mhz * 1000000UL);
        pr_info("a733_tune: GPU set %u MHz ret=%d actual=%lu MHz\n", mhz, ret, rate_mhz(g_gpu));
    } else if (strcmp(cmd, "mbus") == 0) {
        if (!g_mbus || IS_ERR(g_mbus) || !g_ddr || IS_ERR(g_ddr) || mhz < 3 || mhz > 8) return;
        unsigned long target = clk_get_rate(g_ddr) / mhz;
        ret = clk_set_parent(g_mbus, g_ddr);
        if (ret == 0) ret = clk_set_rate(g_mbus, target);
        pr_info("a733_tune: MBUS -> pll-ddr/%u (%lu MHz) ret=%d actual=%lu MHz\n", mhz, target/1000000UL, ret, rate_mhz(g_mbus));
    } else if (strcmp(cmd, "mbus_npu") == 0) {
        /* CAUTION: mbus_npu 1 (852 MHz) resets/freezes at fixed vdd_sys=0.90V. Use mbus 4 0 (696 MHz) instead. */
        if (!g_mbus || IS_ERR(g_mbus) || !g_pll_npu || IS_ERR(g_pll_npu) || mhz < 1 || mhz > 4) return;
        unsigned long target = clk_get_rate(g_pll_npu) / mhz;
        ret = clk_set_parent(g_mbus, g_pll_npu);
        if (ret == 0) ret = clk_set_rate(g_mbus, target);
        pr_info("a733_tune: MBUS -> pll-npu/%u (%lu MHz) ret=%d actual=%lu MHz\n", mhz, target/1000000UL, ret, rate_mhz(g_mbus));
    } else if (strcmp(cmd, "mbus_600") == 0) {
        if (!g_mbus || IS_ERR(g_mbus) || !g_peri600 || IS_ERR(g_peri600)) return;
        ret = clk_set_parent(g_mbus, g_peri600);
        if (ret == 0) ret = clk_set_rate(g_mbus, 600000000UL);
        pr_info("a733_tune: MBUS -> peri0-600m ret=%d actual=%lu MHz\n", ret, rate_mhz(g_mbus));
    } else if (strcmp(cmd, "nsi_800") == 0) {
        /* NOTE: nsi_800 gave +0% Optane gain and set root-port NonFatalErr+ on vf0400; keep NSI at 600 MHz. */
        if (!g_nsi || IS_ERR(g_nsi) || !g_peri800 || IS_ERR(g_peri800)) return;
        ret = clk_set_parent(g_nsi, g_peri800);
        if (ret == 0) ret = clk_set_rate(g_nsi, 800000000UL);
        pr_info("a733_tune: NSI -> peri0-800m ret=%d actual=%lu MHz\n", ret, rate_mhz(g_nsi));
    } else if (strcmp(cmd, "nsi_600") == 0) {
        if (!g_nsi || IS_ERR(g_nsi) || !g_peri600 || IS_ERR(g_peri600)) return;
        ret = clk_set_parent(g_nsi, g_peri600);
        if (ret == 0) ret = clk_set_rate(g_nsi, 600000000UL);
        pr_info("a733_tune: NSI -> peri0-600m ret=%d actual=%lu MHz\n", ret, rate_mhz(g_nsi));
    }
}

static ssize_t ctrl_write(struct file *f, const char __user *ubuf, size_t count, loff_t *ppos)
{
    char buf[64], cmd[16];
    unsigned int mhz = 0, mv = 0;
    size_t n = min(count, sizeof(buf) - 1);
    if (copy_from_user(buf, ubuf, n)) return -EFAULT;
    buf[n] = '\0';
    if (sscanf(buf, "%15s %u %u", cmd, &mhz, &mv) >= 2)
        apply_cmd(cmd, mhz, mv);
    return count;
}

static int clocks_show(struct seq_file *m, void *v)
{
    unsigned long ddr = rate_mhz(g_ddr);
    seq_printf(m, "a76_mhz=%lu\na55_mhz=%lu\ndsu_mhz=%lu\nddr_mhz=%lu\nddr_mts=%lu\nnpu_mhz=%lu\ngpu_mhz=%lu\nnsi_mhz=%lu\nmbus_mhz=%lu\n",
               rate_mhz(g_cpub), rate_mhz(g_cpul), rate_mhz(g_dsu),
               ddr, ddr * 2UL, rate_mhz(g_npu), rate_mhz(g_gpu),
               rate_mhz(g_nsi), rate_mhz(g_mbus));
    return 0;
}

static int clocks_open(struct inode *inode, struct file *file) { return single_open(file, clocks_show, NULL); }

static const struct proc_ops clocks_fops = {
    .proc_open = clocks_open, .proc_read = seq_read, .proc_lseek = seq_lseek, .proc_release = single_release,
};
static const struct proc_ops ctrl_fops = {
    .proc_write = ctrl_write,
};

static int __init a733_tune_init(void)
{
    struct device_node *np;
    g_dev_b = get_cpu_device(6);
    if (g_dev_b && g_dev_b->of_node) g_cpub = of_clk_get(g_dev_b->of_node, 0);
    g_dev_l = get_cpu_device(0);
    if (g_dev_l && g_dev_l->of_node) g_cpul = of_clk_get(g_dev_l->of_node, 0);
    np = of_find_node_by_path("/dsufreq@0");
    if (np) { g_dsu = of_clk_get(np, 0); of_node_put(np); }
    np = of_find_node_by_path("/dram");
    if (np) { g_ddr = of_clk_get(np, 0); of_node_put(np); }
    np = of_find_node_by_path("/soc@3000000/npu@3600000");
    if (np) { g_npu = of_clk_get_by_name(np, "clk_npu"); g_pll_npu = of_clk_get_by_name(np, "clk_parent"); of_node_put(np); }
    np = of_find_node_by_path("/soc@3000000/gpu@1800000");
    if (np) {
        g_gpu = of_clk_get_by_name(np, "clk_parent");
        g_peri800 = of_clk_get_by_name(np, "clk_800");
        g_peri600 = of_clk_get_by_name(np, "clk_600");
        g_gpu_pdev = of_find_device_by_node(np);
        of_node_put(np);
    }
    np = of_find_node_by_path("/soc@3000000/nsi-controller@2020000");
    if (np) {
        g_nsi = of_clk_get_by_name(np, "nsi");
        g_mbus = of_clk_get_by_name(np, "bus");
        of_node_put(np);
    }
    g_cpupll = ioremap(CPUPLL_PHYS_BASE, CPUPLL_SIZE);

    if (cpul_mhz && cpul_mv) apply_cmd("cpul", cpul_mhz, cpul_mv);
    if (dsu_mhz) apply_cmd("dsu", dsu_mhz, cpul_mv);
    if (cpub_mhz && cpub_mv) apply_cmd("cpub", cpub_mhz, cpub_mv);
    if (gpu_mhz) apply_cmd("gpu", gpu_mhz, gpu_mv);
    if (mbus_ddr_div) apply_cmd("mbus", mbus_ddr_div, 0);

    g_proc = proc_create("a733_clocks", 0444, NULL, &clocks_fops);
    g_ctrl = proc_create("a733_ctl", 0200, NULL, &ctrl_fops);
    pr_info("a733_tune: active A76=%lu A55=%lu DSU=%lu DDR=%lu(%lu MT/s) NPU=%lu GPU=%lu NSI=%lu MBUS=%lu\n",
            rate_mhz(g_cpub), rate_mhz(g_cpul), rate_mhz(g_dsu),
            rate_mhz(g_ddr), rate_mhz(g_ddr)*2UL, rate_mhz(g_npu), rate_mhz(g_gpu),
            rate_mhz(g_nsi), rate_mhz(g_mbus));
    return 0;
}

static void __exit a733_tune_exit(void)
{
    if (g_ctrl) proc_remove(g_ctrl);
    if (g_proc) proc_remove(g_proc);
    if (g_cpupll) iounmap(g_cpupll);
    if (g_gpu_pdev) put_device(&g_gpu_pdev->dev);
    if (g_cpub && !IS_ERR(g_cpub)) clk_put(g_cpub);
    if (g_cpul && !IS_ERR(g_cpul)) clk_put(g_cpul);
    if (g_dsu && !IS_ERR(g_dsu)) clk_put(g_dsu);
    if (g_ddr && !IS_ERR(g_ddr)) clk_put(g_ddr);
    if (g_npu && !IS_ERR(g_npu)) clk_put(g_npu);
    if (g_pll_npu && !IS_ERR(g_pll_npu)) clk_put(g_pll_npu);
    if (g_peri800 && !IS_ERR(g_peri800)) clk_put(g_peri800);
    if (g_peri600 && !IS_ERR(g_peri600)) clk_put(g_peri600);
    if (g_gpu && !IS_ERR(g_gpu)) clk_put(g_gpu);
    if (g_nsi && !IS_ERR(g_nsi)) clk_put(g_nsi);
    if (g_mbus && !IS_ERR(g_mbus)) clk_put(g_mbus);
}

module_init(a733_tune_init);
module_exit(a733_tune_exit);
MODULE_LICENSE("GPL");
