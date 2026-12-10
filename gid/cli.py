"""Command line of GID on your own data: ``gid check``, ``gid run``, ``gid info`` and ``gid simulate``."""
import argparse
import json
import os
import sys

from .inputs import LOW_VARIANCE, build_input

ORIENTATIONS = ("auto", "samples_in_rows", "samples_in_columns")


def add_input_arguments(ap):
    g = ap.add_argument_group("input")
    g.add_argument("--layer", action="append", default=[], metavar="NAME=FILE",
                   help="one omic table; repeat for every layer (.csv, .tsv, .txt, .xlsx, gzipped or not)")
    g.add_argument("--discrete", nargs="*", default=[], metavar="NAME",
                   help="layers of discrete calls such as GISTIC copy number (cross entropy loss, not standardised)")
    g.add_argument("--levels", nargs="*", type=float, default=None,
                   help="class values of the discrete layers (default: the integers from the lowest to the highest call)")
    g.add_argument("--orientation", choices=ORIENTATIONS, default="auto",
                   help="auto decides by the gene symbols which axis of a table holds the genes")
    g.add_argument("--min-layers", type=int, default=None,
                   help="a sample measured in fewer layers is dropped (default 2; the other layers of a kept sample "
                        "are filled with the feature mean and masked)")
    g.add_argument("--low-variance", type=float, default=LOW_VARIANCE,
                   help="fraction of the features with the lowest variance removed in each layer (default %(default)s)")
    g.add_argument("--groups", default=None, help="table with the group (tissue, subtype, ...) of each sample")
    g.add_argument("--group-column", default=None, help="the column of --groups that holds the labels")
    p = ap.add_argument_group("prior network (one of the two)")
    p.add_argument("--prior", default=None, help="edge list with the columns gene_a, gene_b and score")
    p.add_argument("--string-links", default=None, help="STRING protein links file (9606.protein.links.*.txt)")
    p.add_argument("--string-info", default=None, help="STRING protein info file (9606.protein.info.*.txt)")


def parse_layers(items):
    layers = {}
    for item in items:
        name, sep, path = item.partition("=")
        if not sep or not name or not path:
            raise ValueError(f"--layer needs NAME=FILE, got {item!r}")
        if name in layers:
            raise ValueError(f"the layer {name!r} is given twice")
        layers[name] = path
    if not layers:
        raise ValueError("give at least one --layer NAME=FILE")
    return layers


def input_arguments(args):
    data = dict(layers=parse_layers(args.layer), groups=args.groups, group_column=args.group_column,
                discrete=args.discrete, orientation=args.orientation, min_layers=args.min_layers,
                low_variance=args.low_variance, levels=args.levels)
    prior = dict(prior=args.prior, string_links=args.string_links, string_info=args.string_info)
    return data, prior


def command_check(args):
    data_args, prior_args = input_arguments(args)
    data, report = build_input(**data_args, **prior_args)
    print(report.text())
    if args.out:
        report.save(os.path.join(args.out, "input_report"))
        print(f"report written to {os.path.join(args.out, 'input_report')}")
    return 0


def command_run(args):
    from .api import GID
    data_args, prior_args = input_arguments(args)
    model = GID(out=args.out)
    model.set_data(**data_args).set_prior(edges=prior_args["prior"], string_links=prior_args["string_links"],
                                          string_info=prior_args["string_info"])
    if args.config:
        with open(args.config) as fh:
            config = json.load(fh)
        known = {"hidden_dim", "latent_dim", "dropout", "graph_threshold", "epochs", "batch_size", "lr", "weight_decay", "seed"}
        extra = sorted(set(config) - known - {"cnv_levels"})
        if extra:
            raise ValueError(f"{args.config}: unknown keys {extra}")
        model.set_model_options(**{k: v for k, v in config.items() if k in ("hidden_dim", "latent_dim", "dropout", "graph_threshold")})
        model.set_train_options(**{k: v for k, v in config.items() if k in ("epochs", "batch_size", "lr", "weight_decay", "seed")})
    model.set_model_options(hidden_dim=args.hidden_dim, latent_dim=args.latent_dim, dropout=args.dropout,
                            graph_threshold=args.graph_threshold)
    model.set_train_options(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, weight_decay=args.weight_decay,
                            seed=args.seed, device=args.device)
    model.run(resume=not args.no_resume, group_networks=not args.no_group_networks)
    return 0


def command_info(args):
    path = os.path.join(args.folder, "run.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found: is this a folder written by 'gid run'?")
    with open(path) as fh:
        manifest = json.load(fh)
    print(f"GID {manifest['gid_version']} (torch {manifest['torch_version']}), run on {manifest['device']} at {manifest['created']}")
    print(f"{manifest['n_samples']:,} samples, {manifest['n_genes']:,} genes, layers: {', '.join(manifest['layers'])}")
    print(f"groups ({len(manifest['groups'])}): {', '.join(manifest['groups'][:12])}{', ...' if len(manifest['groups']) > 12 else ''}")
    print("options: " + ", ".join(f"{k}={v}" for k, v in manifest["config"].items()))
    print("files: " + ", ".join(manifest["files"]))
    return 0


def command_simulate(args):
    from .simulate import simulate
    sim = simulate(n_samples=args.n_samples, n_omics=args.n_omics, n_features=args.n_features, n_groups=args.n_groups,
                   signal=args.signal, noise=args.noise, partial=args.partial, missing=args.missing, seed=args.seed)
    files = sim.save(args.out)
    print(sim)
    print(f"\nwritten to {args.out}: one table per omic ({', '.join(os.path.basename(p) for p in files['layers'].values())}), "
          f"samples.csv, prior.tsv and truth/")
    arguments = sim.command_line(files, low_variance=0)
    print("\nnext (--low-variance 0 keeps every simulated feature; without it the 20% of the features with the lowest "
          "variance in each omic are dropped):")
    print(f"  gid check {arguments}")
    print(f"  gid run {arguments} --out {os.path.join(args.out, 'run')} --epochs 200")
    return 0


def build_parser():
    ap = argparse.ArgumentParser(prog="gid", description="Graph inferred deconvolution of sample-specific association networks")
    sub = ap.add_subparsers(dest="command", required=True)

    c = sub.add_parser("check", help="what the model would use of your tables, without training")
    add_input_arguments(c)
    c.add_argument("--out", default=None, help="folder for the report tables (<out>/input_report)")
    c.set_defaults(func=command_check)

    r = sub.add_parser("run", help="check the input, train the model and infer the networks")
    add_input_arguments(r)
    r.add_argument("--out", required=True, help="output folder")
    r.add_argument("--config", default=None, help="json file with hyperparameters (the files of configs/)")
    m = r.add_argument_group("options (the defaults are those of the paper)")
    m.add_argument("--hidden-dim", type=int, default=None)
    m.add_argument("--latent-dim", type=int, default=None)
    m.add_argument("--dropout", type=float, default=None)
    m.add_argument("--graph-threshold", type=float, default=None, help="prior scores below this are not edges (0.7)")
    m.add_argument("--epochs", type=int, default=None)
    m.add_argument("--batch-size", type=int, default=None)
    m.add_argument("--lr", type=float, default=None)
    m.add_argument("--weight-decay", type=float, default=None)
    m.add_argument("--seed", type=int, default=None)
    m.add_argument("--device", default="auto", help="auto, cpu or cuda")
    m.add_argument("--no-resume", action="store_true", help="train again even if the folder holds a model of the same data")
    m.add_argument("--no-group-networks", action="store_true", help="skip the mean network of every group")
    r.set_defaults(func=command_run)

    s = sub.add_parser("simulate", help="write simulated multi omics tables: you choose samples, omics and features")
    s.add_argument("--n-samples", type=int, default=150, help="samples in the study (default %(default)s)")
    s.add_argument("--n-omics", type=int, default=5,
                   help="omics, 2 or more: mrna, protein, crispr, methylation, cnv (discrete), omic6, ... (default %(default)s)")
    s.add_argument("--n-features", type=int, default=200,
                   help="features in every omic, the same ones in all omics; at least 20 (default %(default)s)")
    s.add_argument("--n-groups", type=int, default=5, help="groups of samples, like tissues (default %(default)s)")
    s.add_argument("--signal", type=float, default=1.0, help="how different the groups are; 0 for no difference (default %(default)s)")
    s.add_argument("--noise", type=float, default=1.0, help="scale of the noise (default %(default)s)")
    s.add_argument("--partial", type=float, default=0.2,
                   help="share of the samples measured in only some of the omics; needs 3 or more omics (default %(default)s)")
    s.add_argument("--missing", type=float, default=0.02,
                   help="share of the values missing at random in every continuous omic (default %(default)s)")
    s.add_argument("--seed", type=int, default=42, help="the same options and seed give the same data (default %(default)s)")
    s.add_argument("--out", required=True, help="output folder")
    s.set_defaults(func=command_simulate)

    i = sub.add_parser("info", help="summary of a finished run")
    i.add_argument("folder")
    i.set_defaults(func=command_info)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, FileNotFoundError, RuntimeError, KeyError) as err:
        print(f"gid: error: {err}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
