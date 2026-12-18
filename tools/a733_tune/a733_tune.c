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

static unsigned int dsu_mhz = 0;
module_param(dsu_mhz, uint, 0444);
static unsigned int cpul_mhz = 0;
module_param(cpul_mhz, uint, 0444);
static unsigned int cpul_mv = 0;
module_param(cpul_mv, uint, 0444);
static unsigned int cpub_mhz = 0;
module_param(cpub_mhz, uint, 0444);
static unsigned int cpub_mv = 0;
module_param(cpub_mv, uint, 0444);
static unsigned int nsi_800 = 0;
module_param(nsi_800, uint, 0444);

static struct clk *g_cpub, *g_cpul, *g_dsu, *g_ddr, *g_npu, *g_gpu, *g_nsi, *g_nsi_p, *g_mbus;
static struct proc_dir_entry *g_proc;

static unsigned long rate_mhz(struct clk *c) {
    return (c && !IS_ERR(c)) ? (clk_get_rate(c) / 1000000UL) : 0;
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

static int clocks_open(struct inode *inode, struct file *file)
{
    return single_open(file, clocks_show, NULL);
}

static const struct proc_ops clocks_fops = {
    .proc_open    = clocks_open,
    .proc_read    = seq_read,
    .proc_lseek   = seq_lseek,
    .proc_release = single_release,
};

static int __init a733_tune_init(void)
{
    struct device_node *np;
    struct device *dev;
    int ret;

    dev = get_cpu_device(6);
    if (dev && dev->of_node) g_cpub = of_clk_get(dev->of_node, 0);
    dev = get_cpu_device(0);
    if (dev && dev->of_node) g_cpul = of_clk_get(dev->of_node, 0);

    np = of_find_node_by_path("/dsufreq@0");
    if (np) { g_dsu = of_clk_get(np, 0); of_node_put(np); }
    np = of_find_node_by_path("/dram");
    if (np) { g_ddr = of_clk_get(np, 0); of_node_put(np); }
    np = of_find_node_by_path("/soc@3000000/npu@3600000");
    if (np) { g_npu = of_clk_get_by_name(np, "clk_npu"); of_node_put(np); }
    np = of_find_node_by_path("/soc@3000000/gpu@1800000");
    if (np) {
        g_gpu = of_clk_get_by_name(np, "clk_parent");
        g_nsi_p = of_clk_get_by_name(np, "clk_800");
        of_node_put(np);
    }
    np = of_find_node_by_path("/soc@3000000/nsi-controller@2020000");
    if (np) {
        g_nsi = of_clk_get_by_name(np, "nsi");
        g_mbus = of_clk_get_by_name(np, "bus");
        of_node_put(np);
    }

    if (cpul_mhz >= 1400 && cpul_mhz <= 2200 && cpul_mv >= 900 && cpul_mv <= 1180) {
        dev = get_cpu_device(0);
        if (dev) {
            ret = dev_pm_opp_add(dev, (unsigned long)cpul_mhz * 1000000UL, (unsigned long)cpul_mv * 1000UL);
            if (ret == 0 || ret == -EEXIST)
                dev_pm_opp_set_rate(dev, (unsigned long)cpul_mhz * 1000000UL);
        }
    }
    if (dsu_mhz >= 780 && dsu_mhz <= 2002 && g_dsu && !IS_ERR(g_dsu)) {
        clk_set_rate(g_dsu, (unsigned long)dsu_mhz * 1000000UL);
    }
    if (cpub_mhz >= 1800 && cpub_mhz <= 2366 && cpub_mv >= 1000 && cpub_mv <= 1250) {
        dev = get_cpu_device(6);
        if (dev) {
            ret = dev_pm_opp_add(dev, (unsigned long)cpub_mhz * 1000000UL, (unsigned long)cpub_mv * 1000UL);
            if (ret == 0 || ret == -EEXIST)
                dev_pm_opp_set_rate(dev, (unsigned long)cpub_mhz * 1000000UL);
        }
    }
    if (nsi_800 && g_nsi && !IS_ERR(g_nsi) && g_nsi_p && !IS_ERR(g_nsi_p)) {
        ret = clk_set_parent(g_nsi, g_nsi_p);
        pr_info("a733_tune: nsi clk_set_parent(800m) ret=%d rate=%lu\n", ret, clk_get_rate(g_nsi));
        if (ret == 0 && clk_get_rate(g_nsi) != 800000000UL) {
            ret = clk_set_rate(g_nsi, 800000000UL);
            pr_info("a733_tune: nsi clk_set_rate(800m) ret=%d rate=%lu\n", ret, clk_get_rate(g_nsi));
        }
    }

    g_proc = proc_create("a733_clocks", 0444, NULL, &clocks_fops);
    pr_info("a733_tune: active A76=%lu A55=%lu DSU=%lu DDR=%lu(%lu MT/s) NPU=%lu GPU=%lu NSI=%lu MBUS=%lu\n",
            rate_mhz(g_cpub), rate_mhz(g_cpul), rate_mhz(g_dsu),
            rate_mhz(g_ddr), rate_mhz(g_ddr)*2UL, rate_mhz(g_npu), rate_mhz(g_gpu),
            rate_mhz(g_nsi), rate_mhz(g_mbus));
    return 0;
}

static void __exit a733_tune_exit(void)
{
    if (g_proc) proc_remove(g_proc);
    if (g_cpub && !IS_ERR(g_cpub)) clk_put(g_cpub);
    if (g_cpul && !IS_ERR(g_cpul)) clk_put(g_cpul);
    if (g_dsu && !IS_ERR(g_dsu)) clk_put(g_dsu);
    if (g_ddr && !IS_ERR(g_ddr)) clk_put(g_ddr);
    if (g_npu && !IS_ERR(g_npu)) clk_put(g_npu);
    if (g_gpu && !IS_ERR(g_gpu)) clk_put(g_gpu);
    if (g_nsi && !IS_ERR(g_nsi)) clk_put(g_nsi);
    if (g_nsi_p && !IS_ERR(g_nsi_p)) clk_put(g_nsi_p);
    if (g_mbus && !IS_ERR(g_mbus)) clk_put(g_mbus);
}

module_init(a733_tune_init);
module_exit(a733_tune_exit);
MODULE_LICENSE("GPL");
