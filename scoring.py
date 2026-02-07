"""
Santa 2025 Metric
For each N-tree configuration, calculate the bounding square divided by N.
Final score is the sum of the scores across all configurations.

A scaling factor is used to maintain reasonably precise floating point
calculations in the shapley (v 2.1.2) library.
"""

from decimal import Decimal, getcontext

import pandas as pd
from shapely import affinity, touches
from shapely.geometry import Polygon
from shapely.ops import unary_union
from shapely.strtree import STRtree
from shapely.geometry import mapping
from typing import Optional

# Optional visualization imports
try:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as MplPolygon
    from matplotlib.collections import PatchCollection
except Exception:
    plt = None
    MplPolygon = None
    PatchCollection = None

# Decimal precision and scaling factor
getcontext().prec = 25
scale_factor = Decimal('1e18')


class ParticipantVisibleError(Exception):
    pass


class ChristmasTree:
    """Represents a single, rotatable Christmas tree of a fixed size."""

    def __init__(self, center_x='0', center_y='0', angle='0'):
        """Initializes the Christmas tree with a specific position and rotation."""
        self.center_x = Decimal(center_x)
        self.center_y = Decimal(center_y)
        self.angle = Decimal(angle)

        trunk_w = Decimal('0.15')
        trunk_h = Decimal('0.2')
        base_w = Decimal('0.7')
        mid_w = Decimal('0.4')
        top_w = Decimal('0.25')
        tip_y = Decimal('0.8')
        tier_1_y = Decimal('0.5')
        tier_2_y = Decimal('0.25')
        base_y = Decimal('0.0')
        trunk_bottom_y = -trunk_h

        initial_polygon = Polygon(
            [
                # Start at Tip
                (Decimal('0.0') * scale_factor, tip_y * scale_factor),
                # Right side - Top Tier
                (top_w / Decimal('2') * scale_factor, tier_1_y * scale_factor),
                (top_w / Decimal('4') * scale_factor, tier_1_y * scale_factor),
                # Right side - Middle Tier
                (mid_w / Decimal('2') * scale_factor, tier_2_y * scale_factor),
                (mid_w / Decimal('4') * scale_factor, tier_2_y * scale_factor),
                # Right side - Bottom Tier
                (base_w / Decimal('2') * scale_factor, base_y * scale_factor),
                # Right Trunk
                (trunk_w / Decimal('2') * scale_factor, base_y * scale_factor),
                (trunk_w / Decimal('2') * scale_factor, trunk_bottom_y * scale_factor),
                # Left Trunk
                (-(trunk_w / Decimal('2')) * scale_factor, trunk_bottom_y * scale_factor),
                (-(trunk_w / Decimal('2')) * scale_factor, base_y * scale_factor),
                # Left side - Bottom Tier
                (-(base_w / Decimal('2')) * scale_factor, base_y * scale_factor),
                # Left side - Middle Tier
                (-(mid_w / Decimal('4')) * scale_factor, tier_2_y * scale_factor),
                (-(mid_w / Decimal('2')) * scale_factor, tier_2_y * scale_factor),
                # Left side - Top Tier
                (-(top_w / Decimal('4')) * scale_factor, tier_1_y * scale_factor),
                (-(top_w / Decimal('2')) * scale_factor, tier_1_y * scale_factor),
            ]
        )
        rotated = affinity.rotate(initial_polygon, float(self.angle), origin=(0, 0))
        self.polygon = affinity.translate(rotated,
                                          xoff=float(self.center_x * scale_factor),
                                          yoff=float(self.center_y * scale_factor))


def _scale_down(geom):
    """Return a copy of geom scaled down by the global scale_factor for plotting.

    If geom is empty, returns it unchanged.
    """
    try:
        sf = float(scale_factor)
    except Exception:
        sf = float(scale_factor)
    if geom.is_empty:
        return geom
    return affinity.scale(geom, xfact=1.0 / sf, yfact=1.0 / sf, origin=(0, 0))


def find_overlaps(submission: pd.DataFrame):
    """Find overlapping tree pairs in a submission.

    Returns a list of dicts: {
      'group': group_id,
      'i': index_i,
      'j': index_j,
      'id_i': id_i,
      'id_j': id_j,
      'intersection': shapely geometry (scaled down)
    }
    """
    submission = submission.copy()
    # Ensure columns are strings and remove leading 's' if present (same format as score)
    data_cols = ['x', 'y', 'deg']
    submission = submission.astype(str)
    for c in data_cols:
        if submission[c].str.startswith('s').all():
            submission[c] = submission[c].str[1:]

    submission['tree_count_group'] = submission['id'].astype(str).str.split('_').str[0]

    overlaps = []
    for group, df_group in submission.groupby('tree_count_group'):
        placed = []
        ids = []
        for _, row in df_group.iterrows():
            t = ChristmasTree(row['x'], row['y'], row['deg'])
            placed.append(t.polygon)
            ids.append(row['id'])

        r_tree = STRtree(placed)
        for i, poly in enumerate(placed):
            indices = r_tree.query(poly)
            for j in indices:
                if j <= i:
                    continue
                other = placed[j]
                # Use intersects and not touches to match scoring logic
                if poly.intersects(other) and not poly.touches(other):
                    inter = poly.intersection(other)
                    if not inter.is_empty:
                        overlaps.append({
                            'group': group,
                            'i': i,
                            'j': j,
                            'id_i': ids[i],
                            'id_j': ids[j],
                            'intersection': _scale_down(inter)
                        })
    return overlaps


def visualize_submission(submission: pd.DataFrame, group: Optional[str] = None, figsize=(6, 6),
                         show_overlaps: bool = True, save_path: Optional[str] = None,
                         group_scores: Optional[dict] = None, group_sides: Optional[dict] = None):
    """Visualize the placement of trees and highlight overlaps.

    - `submission`: DataFrame with columns `id`, `x`, `y`, `deg` (same format used by score)
    - `group`: optional group id (e.g. '002'); if None, visualize all groups in sequence
    - `show_overlaps`: when True, fill overlap areas in red
    - `save_path`: if provided, save figure to this path instead of (or in addition to) showing

    Returns the list of overlaps (see `find_overlaps`). Requires `matplotlib` to be available.
    """
    if plt is None:
        raise RuntimeError('matplotlib is required for visualize_submission')

    submission = submission.copy()
    # Preprocess numeric columns (strip leading 's' if present)
    data_cols = ['x', 'y', 'deg']
    submission = submission.astype(str)
    for c in data_cols:
        if submission[c].str.startswith('s').all():
            submission[c] = submission[c].str[1:]

    submission['tree_count_group'] = submission['id'].astype(str).str.split('_').str[0]
    groups = [group] if group is not None else sorted(submission['tree_count_group'].unique())
    all_overlaps = []

    for g in groups:
        df_group = submission[submission['tree_count_group'] == g]
        if df_group.empty:
            continue

        placed = []
        ids = []
        for _, row in df_group.iterrows():
            t = ChristmasTree(row['x'], row['y'], row['deg'])
            placed.append(_scale_down(t.polygon))
            ids.append(row['id'])

        overlaps = []
        r_tree = STRtree(placed)
        for i, poly in enumerate(placed):
            indices = r_tree.query(poly)
            for j in indices:
                if j <= i:
                    continue
                other = placed[j]
                if poly.intersects(other) and not poly.touches(other):
                    inter = poly.intersection(other)
                    if not inter.is_empty:
                        overlaps.append({'i': i, 'j': j, 'id_i': ids[i], 'id_j': ids[j], 'intersection': inter})

        all_overlaps.extend([dict(group=g, **ov) for ov in overlaps])

        # plotting
        fig, ax = plt.subplots(figsize=figsize)
        patches = []
        colors = []
        for poly in placed:
            # exterior coords
            if poly.is_empty:
                continue
            exterior = list(poly.exterior.coords)
            if MplPolygon is None:
                # fallback: plot outline directly
                xs, ys = zip(*exterior)
                ax.plot(xs, ys, color='k')
            else:
                patches.append(MplPolygon(exterior, closed=True))
                colors.append((0.8, 0.9, 1.0, 0.6))

        if PatchCollection is not None and patches:
            pc = PatchCollection(patches, facecolor=colors, edgecolor='k', linewidths=0.8)
            ax.add_collection(pc)

        # draw overlaps
        if show_overlaps:
            for ov in overlaps:
                geom = ov['intersection']
                # intersection may be MultiPolygon
                geoms = [geom] if geom.geom_type == 'Polygon' else list(geom.geoms)
                for gpoly in geoms:
                    if gpoly.is_empty:
                        continue
                    ex = list(gpoly.exterior.coords)
                    if MplPolygon is None:
                        xs, ys = zip(*list(gpoly.exterior.coords))
                        ax.fill(xs, ys, color=(1.0, 0.4, 0.4, 0.8), edgecolor='red')
                    else:
                        patch = MplPolygon(ex, closed=True)
                        ax.add_patch(patch)
                        patch.set_facecolor((1.0, 0.4, 0.4, 0.8))
                        patch.set_edgecolor('red')

        # labels
        for idx, poly in enumerate(placed):
            if poly.is_empty:
                continue
            c = poly.centroid
            ax.text(c.x, c.y, ids[idx], fontsize=8, ha='center', va='center')

        ax.set_title(f'Group {g} placement (overlaps highlighted)')

        # draw bounding square frame around placed polygons
        try:
            union = unary_union(placed)
            if not union.is_empty:
                b = union.bounds  # minx, miny, maxx, maxy
                side = max(b[2] - b[0], b[3] - b[1])
                cx = (b[0] + b[2]) / 2.0
                cy = (b[1] + b[3]) / 2.0
                sq_minx = cx - side / 2.0
                sq_miny = cy - side / 2.0
                sq_maxx = cx + side / 2.0
                sq_maxy = cy + side / 2.0
                rx = [sq_minx, sq_maxx, sq_maxx, sq_minx, sq_minx]
                ry = [sq_miny, sq_miny, sq_maxy, sq_maxy, sq_miny]
                ax.plot(rx, ry, color='black', linestyle='-', linewidth=1.2)
        except Exception:
            pass

        # draw score and side info in the figure margin (outside axes)
        info_lines = []
        if group_scores and g in group_scores and group_scores[g] is not None:
            try:
                info_lines.append(f"Score: {group_scores[g]:.12f}")
            except Exception:
                info_lines.append(f"Score: {group_scores[g]}")
        if group_sides and g in group_sides and group_sides[g] is not None:
            try:
                info_lines.append(f"Side: {group_sides[g]:.12f}")
            except Exception:
                info_lines.append(f"Side: {group_sides[g]}")
        if info_lines:
            # put text in the top-left margin of the figure
            fig.text(0.01, 0.995, "\n".join(info_lines), fontsize=9, va='top', ha='left',
                     bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))
            fig.subplots_adjust(top=0.88)
        ax.autoscale_view()
        ax.set_aspect('equal')

        if save_path:
            out = save_path.replace('{group}', str(g)) if '{group}' in save_path else save_path
            fig.savefig(out, bbox_inches='tight')
        else:
            plt.show()

    return all_overlaps



def score(solution: pd.DataFrame, submission: pd.DataFrame, row_id_column_name: str) -> float:
    """
    For each n-tree configuration, the metric calculates the bounding square
    volume divided by n, summed across all configurations.

    This metric uses shapely v2.1.2.

    Examples
    -------
    >>> import pandas as pd
    >>> row_id_column_name = 'id'
    >>> data = [['002_0', 's-0.2', 's-0.3', 's335'], ['002_1', 's0.49', 's0.21', 's155']]
    >>> submission = pd.DataFrame(columns=['id', 'x', 'y', 'deg'], data=data)
    >>> solution = submission[['id']].copy()
    >>> score(solution, submission, row_id_column_name)
    0.877038143325...
    """

    # remove the leading 's' from submissions
    data_cols = ['x', 'y', 'deg']
    submission = submission.astype(str)
    for c in data_cols:
        if not submission[c].str.startswith('s').all():
            raise ParticipantVisibleError(f'Value(s) in column {c} found without `s` prefix.')
        submission[c] = submission[c].str[1:]

    # enforce value limits
    limit = 100
    bad_x = (submission['x'].astype(float) < -limit).any() or \
            (submission['x'].astype(float) > limit).any()
    bad_y = (submission['y'].astype(float) < -limit).any() or \
            (submission['y'].astype(float) > limit).any()
    if bad_x or bad_y:
        raise ParticipantVisibleError('x and/or y values outside the bounds of -100 to 100.')

    # grouping puzzles to score
    submission['tree_count_group'] = submission['id'].str.split('_').str[0]

    total_score = Decimal('0.0')
    for group, df_group in submission.groupby('tree_count_group'):
        num_trees = len(df_group)

        # Create tree objects from the submission values
        placed_trees = []
        for _, row in df_group.iterrows():
            placed_trees.append(ChristmasTree(row['x'], row['y'], row['deg']))

        # Check for collisions using neighborhood search
        all_polygons = [p.polygon for p in placed_trees]
        r_tree = STRtree(all_polygons)

        # Checking for collisions
        for i, poly in enumerate(all_polygons):
            indices = r_tree.query(poly)
            for index in indices:
                if index == i:  # don't check against self
                    continue
                if poly.intersects(all_polygons[index]) and not poly.touches(all_polygons[index]):
                    raise ParticipantVisibleError(f'Overlapping trees in group {group}')

        # Calculate score for the group
        bounds = unary_union(all_polygons).bounds
        # Use the largest edge of the bounding rectangle to make a square boulding box
        side_length_scaled = max(bounds[2] - bounds[0], bounds[3] - bounds[1])

        group_score = (Decimal(side_length_scaled) ** 2) / (scale_factor**2) / Decimal(num_trees)
        total_score += group_score

    return float(total_score)