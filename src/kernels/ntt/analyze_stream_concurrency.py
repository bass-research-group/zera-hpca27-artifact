#!/usr/bin/env python3
"""
Analyze stream concurrency from nsys sqlite profiles.
Measures actual vs theoretical stream utilization.
"""

import sqlite3
import sys
import os
import subprocess
from collections import defaultdict

def analyze_profile(sqlite_path):
    """Analyze a single nsys profile for stream concurrency metrics."""
    if not os.path.exists(sqlite_path):
        return None
    
    conn = sqlite3.connect(sqlite_path)
    cur = conn.cursor()
    
    results = {}
    
    # Basic counts
    cur.execute("SELECT COUNT(DISTINCT streamId) FROM CUPTI_ACTIVITY_KIND_KERNEL")
    results['unique_streams'] = cur.fetchone()[0]
    
    cur.execute("SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_KERNEL")
    results['total_kernels'] = cur.fetchone()[0]
    
    # Get all kernel timings
    cur.execute("""
        SELECT start, end, streamId, shortName 
        FROM CUPTI_ACTIVITY_KIND_KERNEL 
        ORDER BY start
    """)
    all_kernels = cur.fetchall()
    
    if not all_kernels:
        conn.close()
        return results
    
    # Analyze concurrency with sweep-line algorithm
    events = []
    for start, end, stream, name in all_kernels:
        events.append((start, 1, stream))   # kernel start
        events.append((end, -1, stream))    # kernel end
    events.sort()
    
    # Track concurrent kernels and streams over time
    max_concurrent_kernels = 0
    max_concurrent_streams = 0
    concurrent_kernels = 0
    active_streams = set()
    
    concurrency_histogram = defaultdict(int)  # concurrency level -> total time
    last_time = events[0][0] if events else 0
    
    for time, delta, stream in events:
        # Record time spent at current concurrency level
        if concurrent_kernels > 0:
            concurrency_histogram[concurrent_kernels] += (time - last_time)
        
        # Update state
        if delta > 0:  # kernel start
            concurrent_kernels += 1
            active_streams.add(stream)
        else:  # kernel end
            concurrent_kernels -= 1
            # Note: don't remove from active_streams immediately (stream persists)
        
        max_concurrent_kernels = max(max_concurrent_kernels, concurrent_kernels)
        max_concurrent_streams = max(max_concurrent_streams, len(active_streams))
        last_time = time
    
    results['max_concurrent_kernels'] = max_concurrent_kernels
    results['max_concurrent_streams'] = max_concurrent_streams
    
    # Calculate average concurrency
    total_time = sum(concurrency_histogram.values())
    weighted_sum = sum(level * time for level, time in concurrency_histogram.items())
    results['avg_concurrent_kernels'] = weighted_sum / total_time if total_time > 0 else 0
    
    # Calculate time spent at different concurrency levels
    results['time_at_1_concurrent'] = concurrency_histogram.get(1, 0) / total_time if total_time > 0 else 0
    results['time_at_max_concurrent'] = concurrency_histogram.get(max_concurrent_kernels, 0) / total_time if total_time > 0 else 0
    
    # Kernels per stream distribution
    cur.execute("""
        SELECT streamId, COUNT(*) as cnt 
        FROM CUPTI_ACTIVITY_KIND_KERNEL 
        GROUP BY streamId 
        ORDER BY cnt DESC
    """)
    stream_dist = cur.fetchall()
    results['kernels_per_stream'] = stream_dist
    
    conn.close()
    return results


def main():
    if len(sys.argv) < 2:
        # If no argument, look for default profile
        sqlite_path = 'stream_profile.sqlite'
    else:
        sqlite_path = sys.argv[1]
    
    print(f"Analyzing: {sqlite_path}")
    print("=" * 60)
    
    results = analyze_profile(sqlite_path)
    
    if not results:
        print("No data found!")
        return
    
    print(f"Total kernels launched:       {results['total_kernels']}")
    print(f"Unique streams used:          {results['unique_streams']}")
    print(f"Max concurrent kernels:       {results['max_concurrent_kernels']}")
    print(f"Max concurrent streams:       {results['max_concurrent_streams']}")
    print(f"Avg concurrent kernels:       {results['avg_concurrent_kernels']:.2f}")
    print(f"Time at 1 concurrent:         {results['time_at_1_concurrent']*100:.1f}%")
    print(f"Time at max concurrent:       {results['time_at_max_concurrent']*100:.1f}%")
    
    print("\n=== Stream Utilization ===")
    if 'kernels_per_stream' in results:
        total = results['total_kernels']
        for stream_id, count in results['kernels_per_stream'][:10]:
            pct = count / total * 100
            bar = '█' * int(pct / 2)
            print(f"  Stream {stream_id:>3}: {count:>6} kernels ({pct:>5.1f}%) {bar}")
        if len(results['kernels_per_stream']) > 10:
            print(f"  ... and {len(results['kernels_per_stream']) - 10} more streams")


if __name__ == '__main__':
    main()
