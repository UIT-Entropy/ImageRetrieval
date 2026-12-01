from collections import deque
from math import inf


def ordered_paths(ids, scores, target, max_gap):
    """Return the best sequence through each eligible target position."""
    width = len(ids)
    gap = max_gap or width

    def sweep(order, positions):
        order = list(order)
        positions = list(positions)
        steps = [scores[step] for step in order]
        values = [steps[0].get(ids[i], -inf) for i in positions]
        parents = []
        for step in steps[1:]:
            queue = deque()
            next_values = [-inf] * width
            links = [-1] * width
            for j, i in enumerate(positions):
                while queue and queue[0] < j - gap:
                    queue.popleft()
                if queue and ids[i] in step:
                    links[j] = queue[0]
                    next_values[j] = values[queue[0]] + step[ids[i]]
                if j + 1 < width and values[j] != -inf:
                    while queue and values[queue[-1]] < values[j]:
                        queue.pop()
                    queue.append(j)
            parents.append(links)
            values = next_values
        return values, parents, positions

    left, left_parents, forward = sweep(range(target + 1), range(width))
    right, right_parents, reverse = sweep(range(len(scores) - 1, target - 1, -1),
                                         range(width - 1, -1, -1))

    def trace(index, parents, positions):
        path = [ids[positions[index]]]
        for links in reversed(parents):
            index = links[index]
            path.append(ids[positions[index]])
        return path

    for i, image_id in enumerate(ids):
        j = width - 1 - i
        if left[i] == -inf or right[j] == -inf:
            continue
        path = trace(i, left_parents, forward)[::-1] + trace(j, right_parents, reverse)[1:]
        yield image_id, (left[i] + right[j] - scores[target][image_id]) / len(scores), path
