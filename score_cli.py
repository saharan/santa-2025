#!/usr/bin/env python3
"""Compute scores for submissions using scoring.score

Usage:
  python score_cli.py submission.csv
  cat submission.csv | python score_cli.py -
"""
import sys
import argparse
import io
from decimal import Decimal, getcontext
from typing import Optional

import pandas as pd

from scoring import score

# use extra precision internally to keep 12f outputs stable
getcontext().prec = max(getcontext().prec, 40)


def main():
    parser = argparse.ArgumentParser(description='Score a submission CSV using scoring.score')
    parser.add_argument('csvfile', nargs='?', default=None,
                        help='Path to submission CSV or - to read from stdin (optional when using --dir)')
    parser.add_argument('--dir', dest='dirpath', default=None,
                        help='Path to a directory containing sequential CSV files to score and sum')
    parser.add_argument('--concat-out', dest='concat_out', default=None,
                        help='If set with --dir, concatenate all matched CSVs and write to this path (CSV). Errors on duplicate groups')
    parser.add_argument('--id-col', default='id', help='Row id column name used by scoring.score')
    parser.add_argument('--save-visuals', default=None,
                        help="Path pattern to save visualization images. Use '{group}' to include group id. e.g. out_{group}.png")
    args = parser.parse_args()

    # require either a csvfile or a directory to process
    if args.dirpath is None and args.csvfile is None:
        parser.error('the following arguments are required: csvfile (or use --dir)')

    id_col = args.id_col
    def score_dataframe(df_in):
        # Ensure columns exist
        required = {id_col, 'x', 'y', 'deg'}
        if not required.issubset(df_in.columns):
            raise ValueError(f'Missing required columns: {required - set(df_in.columns)}')

        # Add group column matching scoring's grouping behaviour
        df_work = df_in.copy()
        df_work['tree_count_group'] = df_work[id_col].astype(str).str.split('_').str[0]

        groups = sorted(df_work['tree_count_group'].unique())
        group_scores = {}
        total_local = 0.0
        group_sides = {}

        # prepare cleaned copy for geometry ops (strip leading 's' like scoring.score expects)
        df_clean = df_work.copy().astype(str)
        for c in ['x', 'y', 'deg']:
            if df_clean[c].str.startswith('s').all():
                df_clean[c] = df_clean[c].str[1:]

        for g in groups:
            subm = df_work[df_work['tree_count_group'] == g].copy()
            sol = subm[[id_col]].copy()
            try:
                gs = score(sol, subm, id_col)
            except Exception as e:
                print(f'Error scoring group {g}:', e, file=sys.stderr)
                gs = None
            group_scores[g] = gs
            if gs is not None:
                total_local += float(gs)

            # compute actual side length in coordinate units using scoring's geometry
            try:
                from scoring import ChristmasTree, scale_factor
                from shapely.ops import unary_union

                all_polys = []
                # use cleaned coordinates for geometry
                subm_clean = df_clean[df_clean['tree_count_group'] == g]
                for _, row in subm_clean.iterrows():
                    t = ChristmasTree(row['x'], row['y'], row['deg'])
                    all_polys.append(t.polygon)
                if all_polys:
                    b = unary_union(all_polys).bounds
                    side_scaled = max(b[2] - b[0], b[3] - b[1])
                    try:
                        sf = float(scale_factor)
                        group_sides[g] = float(side_scaled) / sf
                    except Exception:
                        group_sides[g] = None
                else:
                    group_sides[g] = 0.0
            except Exception:
                group_sides[g] = None

        # print per-group info
        for g in groups:
            val = group_scores[g]
            side = group_sides.get(g)
            if val is None:
                print(f'Group {g}: ERROR', end='')
            else:
                print(f'Group {g}: {val:.12f}', end='')
            if side is None:
                print('  Side: unknown')
            else:
                print(f'  Side: {side:.12f}')

        # Print overlap pairs per group (if any)
        try:
            from scoring import find_overlaps
            df_overlap = df_work.copy()
            if id_col != 'id':
                df_overlap = df_overlap.rename(columns={id_col: 'id'})
            overlaps = find_overlaps(df_overlap)
            if overlaps:
                print('\nOverlaps detected:')
                by_group = {}
                for ov in overlaps:
                    g = ov.get('group')
                    by_group.setdefault(g, []).append((ov.get('id_i'), ov.get('id_j')))

                for g in sorted(by_group.keys()):
                    pairs = by_group[g]
                    print(f'Group {g}:')
                    for a, b in pairs:
                        print(f'  {a}  <->  {b}')
            else:
                print('\nNo overlaps detected.')
        except Exception as e:
            print('Could not compute overlaps:', e, file=sys.stderr)

        return total_local, group_scores, group_sides

    # handle directory mode if requested
    if args.dirpath:
        import os
        # list files that match exactly digits + .csv, and sort numerically
        import re
        entries = [f for f in os.listdir(args.dirpath) if re.match(r'^\d+\.csv$', f, re.IGNORECASE)]
        def numeric_key(name):
            m = re.match(r'^(\d+)\.csv$', name, re.IGNORECASE)
            return int(m.group(1)) if m else float('inf')
        entries.sort(key=numeric_key)

        grand_total = 0.0
        concatenated = []
        seen_groups = set()
        subtotals = []

        for ent in entries:
            path = os.path.join(args.dirpath, ent)
            try:
                df = pd.read_csv(path)
            except Exception as e:
                print(f'Failed to read {path}:', e, file=sys.stderr)
                continue

            # if concat requested, check for duplicate groups before adding
            df_local = df.copy()
            if args.concat_out:
                # compute groups for this file
                if id_col not in df_local.columns:
                    print(f'File {ent} missing {id_col} column; cannot concat.', file=sys.stderr)
                    sys.exit(2)
                groups_here = set(df_local[id_col].astype(str).str.split('_').str[0].unique())
                dup = seen_groups.intersection(groups_here)
                if dup:
                    print(f'Duplicate groups {sorted(dup)} found in file {ent}; aborting concat.', file=sys.stderr)
                    sys.exit(2)
                seen_groups.update(groups_here)
                concatenated.append(df_local)

            try:
                subtotal, group_scores, group_sides = score_dataframe(df)
            except Exception as e:
                print(f'Error scoring file {path}:', e, file=sys.stderr)
                continue
            subtotals.append(subtotal)
            print(f'File {ent}: subtotal {subtotal:.12f}')
            # save visuals for this file if requested
            if args.save_visuals:
                pattern_file = args.save_visuals
                try:
                    from scoring import visualize_submission
                    visualize_submission(df, group=None, show_overlaps=True, save_path=pattern_file,
                                         group_scores=group_scores, group_sides=group_sides)
                    print(f'Visualizations saved for {ent} using pattern: {pattern_file}')
                except RuntimeError as re:
                    print('Visualization failed:', re, file=sys.stderr)
                except Exception as e:
                    print('Unexpected error during visualization:', e, file=sys.stderr)
            grand_total += float(subtotal)

        print('subtotals:')
        print(','.join(f'{st:.12f}' for st in subtotals))
        print(f'Grand Total: {grand_total:.12f}')

        if args.concat_out:
            # write concatenated DataFrame
            try:
                out_df = pd.concat(concatenated, ignore_index=True)
                out_df.to_csv(args.concat_out, index=False)
                print(f'Concatenated CSV written to {args.concat_out}')
            except Exception as e:
                print(f'Failed to write concatenated CSV {args.concat_out}:', e, file=sys.stderr)
                sys.exit(1)

        return

    # single-file or stdin mode (original behavior)
    if args.csvfile == '-':
        csv_text = sys.stdin.read()
        df = pd.read_csv(io.StringIO(csv_text))
    else:
        df = pd.read_csv(args.csvfile)

    # Ensure columns exist
    required = {id_col, 'x', 'y', 'deg'}
    if not required.issubset(df.columns):
        print(f'Missing required columns: {required - set(df.columns)}', file=sys.stderr)
        sys.exit(2)

    # Add group column matching scoring's grouping behaviour
    df['tree_count_group'] = df[id_col].astype(str).str.split('_').str[0]

    groups = sorted(df['tree_count_group'].unique())
    group_scores = {}
    total = 0.0
    group_sides = {}
    # prepare cleaned copy for geometry ops (strip leading 's' like scoring.score expects)
    df_clean = df.copy().astype(str)
    for c in ['x', 'y', 'deg']:
        if df_clean[c].str.startswith('s').all():
            df_clean[c] = df_clean[c].str[1:]
    for g in groups:
        subm = df[df['tree_count_group'] == g].copy()
        sol = subm[[id_col]].copy()
        try:
            gs = score(sol, subm, id_col)
        except Exception as e:
            print(f'Error scoring group {g}:', e, file=sys.stderr)
            gs = None
        group_scores[g] = gs
        if gs is not None:
            total += float(gs)

        # compute actual side length in coordinate units using scoring's geometry
        try:
            from scoring import ChristmasTree, scale_factor
            from shapely.ops import unary_union

            all_polys = []
            # use cleaned coordinates for geometry
            subm_clean = df_clean[df_clean['tree_count_group'] == g]
            for _, row in subm_clean.iterrows():
                t = ChristmasTree(row['x'], row['y'], row['deg'])
                all_polys.append(t.polygon)
            if all_polys:
                b = unary_union(all_polys).bounds
                side_scaled = max(b[2] - b[0], b[3] - b[1])
                # convert scaled side to original units using float
                try:
                    sf = float(scale_factor)
                    group_sides[g] = float(side_scaled) / sf
                except Exception:
                    group_sides[g] = None
            else:
                group_sides[g] = 0.0
        except Exception:
            group_sides[g] = None

    for g in groups:
        val = group_scores[g]
        side = group_sides.get(g)
        if val is None:
            print(f'Group {g}: ERROR', end='')
        else:
            print(f'Group {g}: {val:.12f}', end='')
        if side is None:
            print('  Side: unknown')
        else:
            print(f'  Side: {side:.12f}')

    print(f'Total: {total:.12f}')

    # Print overlap pairs per group (if any)
    try:
        from scoring import find_overlaps
        df_overlap = df.copy()
        if id_col != 'id':
            df_overlap = df_overlap.rename(columns={id_col: 'id'})
        overlaps = find_overlaps(df_overlap)
        if overlaps:
            print('\nOverlaps detected:')
            # group by group for nicer display
            by_group = {}
            for ov in overlaps:
                g = ov.get('group')
                by_group.setdefault(g, []).append((ov.get('id_i'), ov.get('id_j')))

            for g in sorted(by_group.keys()):
                pairs = by_group[g]
                print(f'Group {g}:')
                for a, b in pairs:
                    print(f'  {a}  <->  {b}')
        else:
            print('\nNo overlaps detected.')
    except Exception as e:
        print('Could not compute overlaps:', e, file=sys.stderr)

    # Optional: save visualizations per-group
    if args.save_visuals:
        pattern = args.save_visuals
        if '{group}' not in pattern:
            # ensure unique per-group filenames
            if pattern.endswith('.png'):
                pattern = pattern[:-4] + '_{group}.png'
            else:
                pattern = pattern + '_{group}.png'

        try:
            from scoring import visualize_submission
            visualize_submission(df, group=None, show_overlaps=True, save_path=pattern,
                                 group_scores=group_scores, group_sides=group_sides)
            print(f'Visualizations saved using pattern: {pattern}')
        except RuntimeError as re:
            print('Visualization failed:', re, file=sys.stderr)
        except Exception as e:
            print('Unexpected error during visualization:', e, file=sys.stderr)


if __name__ == '__main__':
    main()
