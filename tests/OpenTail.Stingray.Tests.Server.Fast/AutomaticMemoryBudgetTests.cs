using OpenTail.Stingray.Engine.Planning;

namespace OpenTail.Stingray.Tests.Server.Fast;

/// <summary>
/// The shared automatic memory budget (plan 7.5): arithmetic against hand-worked values, the invariant that KV and prefix
/// never exceed the base, and the companion ledger that feeds it.
/// </summary>
public sealed class AutomaticMemoryBudgetTests
{
    private const long Gib = 1024L * 1024L * 1024L;
    private const long Mib = 1024L * 1024L;

    [Fact]
    public void No_companion_on_a_64_GiB_host_with_a_31_GiB_model_gives_KV_half_the_base_and_the_4_GiB_prefix_cap()
    {
        // Base 64 - 31 = 33 GiB. KV = 16.5 GiB. Prefix rule min(4 GiB, 8% of 64 GiB) = 4 GiB; the rest of the base is 16.5 GiB, so the cap does not bind.
        var r = AutomaticMemoryBudget.Derive(64 * Gib, 31 * Gib, 0);
        Assert.Equal(33 * Gib, r.BaseBytes);
        Assert.Equal(33 * Gib / 2, r.KvBytes);
        Assert.Equal(4 * Gib, r.PrefixBytes);
    }

    [Fact]
    public void A_6_GiB_companion_shrinks_the_base_and_halves_into_KV()
    {
        // Base 64 - 31 - 6 = 27 GiB. KV = 13.5 GiB. The prefix stays at its 4 GiB rule.
        var r = AutomaticMemoryBudget.Derive(64 * Gib, 31 * Gib, 6 * Gib);
        Assert.Equal(27 * Gib, r.BaseBytes);
        Assert.Equal(27 * Gib / 2, r.KvBytes);
        Assert.Equal(4 * Gib, r.PrefixBytes);
    }

    [Fact]
    public void A_small_base_gives_the_prefix_rule_of_8_percent_of_total_when_that_is_the_smaller_figure()
    {
        // Total 8 GiB = 8192 MiB; 8% = 655 MiB, below the 4 GiB cap. Base 8 - 6 = 2 GiB, KV = 1 GiB; the rest (1 GiB) is larger than 655 MiB.
        var r = AutomaticMemoryBudget.Derive(8 * Gib, 6 * Gib, 0);
        Assert.Equal(2 * Gib, r.BaseBytes);
        Assert.Equal(1 * Gib, r.KvBytes);
        Assert.Equal(655 * Mib, r.PrefixBytes);
    }

    [Fact]
    public void Near_a_full_host_the_prefix_is_capped_at_what_remains_of_the_base_after_KV()
    {
        // Total 64 GiB; the chat model takes 63.5 GiB, leaving a base of 0.5 GiB. KV = 256 MiB. The 4 GiB prefix rule would
        // exceed the base, so the prefix is the 256 MiB that remains, and KV + prefix == base.
        var r = AutomaticMemoryBudget.Derive(64 * Gib, 63 * Gib + 512 * Mib, 0);
        Assert.Equal(512 * Mib, r.BaseBytes);
        Assert.Equal(256 * Mib, r.KvBytes);
        Assert.Equal(256 * Mib, r.PrefixBytes);
    }

    [Fact]
    public void Weights_larger_than_the_host_give_zero_budgets_not_negative_ones()
    {
        var r = AutomaticMemoryBudget.Derive(16 * Gib, 20 * Gib, 2 * Gib);
        Assert.Equal(0, r.BaseBytes);
        Assert.Equal(0, r.KvBytes);
        Assert.Equal(0, r.PrefixBytes);
    }

    [Fact]
    public void KV_and_prefix_never_add_up_to_more_than_the_base_over_a_grid_of_hosts_and_companions()
    {
        long[] totals = [8 * Gib, 16 * Gib, 32 * Gib, 64 * Gib, 128 * Gib];
        long[] weights = [0, 4 * Gib, 20 * Gib, 31 * Gib, 60 * Gib];
        long[] companions = [0, 1 * Gib, 6 * Gib, 12 * Gib];
        foreach (long total in totals)
            foreach (long weight in weights)
                foreach (long companion in companions)
                {
                    var r = AutomaticMemoryBudget.Derive(total, weight, companion);
                    Assert.True(r.KvBytes >= 0 && r.PrefixBytes >= 0, $"negative budget at total {total}, weight {weight}, companion {companion}");
                    Assert.True(r.KvBytes + r.PrefixBytes <= r.BaseBytes,
                        $"KV + prefix exceeds the base at total {total}, weight {weight}, companion {companion}");
                    Assert.True(r.BaseBytes == Math.Max(0, total - weight - companion),
                        $"base is not total - weights - companions at total {total}, weight {weight}, companion {companion}");
                }
    }

    [Fact]
    public void Ledger_sums_registered_companions_and_replaces_a_name_on_re_register()
    {
        var ledger = new HostMemoryLedger();
        Assert.Equal(0, ledger.ReservedBytes);
        ledger.Register("image", 6 * Gib);
        ledger.Register("speech", 1 * Gib);
        Assert.Equal(7 * Gib, ledger.ReservedBytes);
        ledger.Register("image", 2 * Gib);
        Assert.Equal(3 * Gib, ledger.ReservedBytes);
    }

    [Fact]
    public void Ledger_release_removes_a_name_and_ignores_an_unknown_one()
    {
        var ledger = new HostMemoryLedger();
        ledger.Register("image", 6 * Gib);
        ledger.Release("image");
        ledger.Release("never-registered");
        Assert.Equal(0, ledger.ReservedBytes);
        Assert.Empty(ledger.Snapshot());
    }

    [Fact]
    public void Ledger_rejects_a_negative_size_and_a_blank_name()
    {
        var ledger = new HostMemoryLedger();
        Assert.Throws<ArgumentOutOfRangeException>(() => ledger.Register("image", -1));
        Assert.ThrowsAny<ArgumentException>(() => ledger.Register("  ", 1));
    }

    [Fact]
    public void Ledger_snapshot_is_a_copy_not_a_live_view()
    {
        var ledger = new HostMemoryLedger();
        ledger.Register("image", 6 * Gib);
        var snap = ledger.Snapshot();
        ledger.Register("speech", 1 * Gib);
        Assert.Single(snap);
        Assert.Equal(6 * Gib, snap["image"]);
    }

    private static ExecutionRequest Request(BatchingMode mode, long? kvMb = null, long? prefixMb = null, long chatWeight = 0, long companion = 0) =>
        new()
        {
            ModelPath = "model.gguf",
            BatchingMode = mode,
            KvBudgetMb = kvMb,
            PrefixCacheMb = prefixMb,
            ChatWeightBytes = chatWeight,
            CompanionReservedBytes = companion,
        };

    [Fact]
    public void An_explicit_KV_setting_wins_and_negative_stays_unlimited()
    {
        Assert.Equal(512L, AutomaticMemoryBudget.ResolveBatching(Request(BatchingMode.Continuous, kvMb: 512), "qwen4exp", 64 * Gib).KvBudgetMb);
        Assert.Equal(-1L, AutomaticMemoryBudget.ResolveBatching(Request(BatchingMode.Continuous, kvMb: -1), "qwen4exp", 64 * Gib).KvBudgetMb);
    }

    [Fact]
    public void Continuous_automatic_KV_is_half_the_base_in_MiB_and_qwen4exp_gets_the_derived_prefix()
    {
        // 64 GiB total - 31 GiB chat - 6 GiB companion = 27 GiB base: KV 13.5 GiB = 13824 MiB. Prefix 4 GiB = 4096 MiB.
        var (kv, prefix) = AutomaticMemoryBudget.ResolveBatching(
            Request(BatchingMode.Continuous, chatWeight: 31 * Gib, companion: 6 * Gib), "qwen4exp", 64 * Gib);
        Assert.Equal(13824L, kv);
        Assert.Equal(4096L, prefix);
    }

    [Fact]
    public void Other_architectures_keep_the_engine_prefix_default_and_sequential_plans_carry_no_automatic_values()
    {
        // 64 - 31 = 33 GiB base: KV 16.5 GiB = 16896 MiB, and no derived prefix for a non-qwen4exp architecture.
        var (kv, prefix) = AutomaticMemoryBudget.ResolveBatching(Request(BatchingMode.Continuous, chatWeight: 31 * Gib), "llama", 64 * Gib);
        Assert.Equal(16896L, kv);
        Assert.Null(prefix);

        var sequential = AutomaticMemoryBudget.ResolveBatching(Request(BatchingMode.Sequential, chatWeight: 31 * Gib), "qwen4exp", 64 * Gib);
        Assert.Null(sequential.KvBudgetMb);
        Assert.Null(sequential.PrefixCacheMb);
    }

    [Fact]
    public void An_explicit_prefix_wins_and_a_zero_base_still_gives_one_MiB_of_KV_not_the_engine_automatic_value()
    {
        var explicitPrefix = AutomaticMemoryBudget.ResolveBatching(
            Request(BatchingMode.Continuous, prefixMb: 0, chatWeight: 31 * Gib), "qwen4exp", 64 * Gib);
        Assert.Equal(0L, explicitPrefix.PrefixCacheMb);

        // The chat model alone exceeds the host: base 0, so KV would be 0, which the engine reads as automatic. The floor is 1 MiB.
        var zeroBase = AutomaticMemoryBudget.ResolveBatching(Request(BatchingMode.Continuous, chatWeight: 70 * Gib), "qwen4exp", 64 * Gib);
        Assert.Equal(1L, zeroBase.KvBudgetMb);
    }

    [Fact]
    public void Image_footprint_is_zero_without_a_configured_or_present_checkpoint()
    {
        Assert.Equal(0L, ServerImageGenerator.FootprintBytes(null));
        Assert.Equal(0L, ServerImageGenerator.FootprintBytes(Path.Combine(Path.GetTempPath(), "flux-missing-checkpoint.gguf")));
    }
}
