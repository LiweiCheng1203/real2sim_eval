"""Recompute physical and core-inventory checks. Standard library, Python 3.9+."""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENGINES = ("v1", "mujoco")
TASKS = ("shiguan", "grind_solid", "align")
LIMITS = (10., 5., 1.)  # mm, deg, mm
# Human review of the 60 first base camera frames. Align counts one assembly per post.
PARTS = {
    ("shiguan","v1"): "white_rack yellow_rack platform tube_1 tube_2 tube_5 cup",
    ("shiguan","mujoco"): "white_rack yellow_rack platform tube0 tube1 tube5 beaker",
    ("grind_solid","v1"): "mortar pestle tray small_bowl platform",
    ("grind_solid","mujoco"): "mortar pestle tray rest platform",
    ("align","v1"): "board piece_left piece_right base_0 base_1 base_2 base_3",
    ("align","mujoco"): "sorting_board block0 block1 layer_0_0 layer_1_0 layer_2_0 layer_3_0",
}
AXIAL = {("shiguan","v1"): {"tube_1","tube_2","tube_5"},
         ("shiguan","mujoco"): {"tube0","tube1","tube5"},
         ("grind_solid","v1"): {"pestle"}, ("grind_solid","mujoco"): {"pestle"}}


def read(p):
    with p.open(newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (HERE/name).open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def key(r):
    return (r["task"],r["case"],r["engine"])


def axis(q):
    x,y,z,w = q[-4:]
    n = x*x+y*y+z*z+w*w
    return (2*(x*z+w*y)/n, 2*(y*z-w*x)/n, 1-2*(x*x+y*y)/n)


def tilt(pose):
    dot = sum(a*b for a,b in zip(axis(pose["start"]),axis(pose["end"])))
    return math.degrees(math.acos(max(-1.,min(1.,dot))))


def build_inputs(root, rr):
    orig = {}
    for e in ENGINES:
        for t in TASKS:
            for r in read(root/"physics"/e/t/"objects.csv"):
                k = t,r["case"],e,r["object"]
                assert k not in orig
                orig[k] = r
    pestles = json.loads((root/"physics/v1/grind_solid/evidence.json").read_bytes())["runs"]
    angles = {p["source"]["case"]:tilt(p["poses_xyzw"]["pestle"]) for p in pestles}
    mj = {(r["task"],r["case"],r["object"]):r for r in read(HERE/"mj_axis.csv")}
    objects = []
    for r in read(root/"physics_objects.csv"):
        t,c,e = key(r)
        o = r["object"]
        raw = orig.pop((t,c,e,o))
        for col,src,m in (("displacement_mm","displacement_m",1000),
                          ("initial_penetration_mm","penetration_m",1000),("rotation_deg","rotation_deg",1)):
            assert abs(float(r[col])-float(raw[src])*m)<1.e-7, (key(r),o,col)
            assert 0 <= float(r[col]) < math.inf
        if e == "mujoco":
            z = mj.pop((t,c,o))
            assert z["xml_sha256"] == raw["xml_sha256"] and int(z["hold_steps"])==1200
            assert abs(float(z["mm"])-float(r["displacement_mm"])) < 1.e-5
            assert abs(float(z["deg"])-float(r["rotation_deg"])) < 1.e-4
        axial = o in AXIAL.get((t,e),set())
        a = float(r["rotation_deg"])
        if axial:
            if e == "mujoco":
                a = float(z["axis_deg"])
            elif t == "shiguan":
                a = float(raw["local_z_tilt_deg"])
            else:
                a = round(angles[c],12)
            assert 0 <= a <= float(r["rotation_deg"])+1.e-4
        objects.append(dict(task=t,case=c,engine=e,object=o,shared=r["shared"],
                            displacement_mm=r["displacement_mm"],rotation_deg=r["rotation_deg"],
                            directed_z_only=int(axial),functional_angle_deg=a,
                            initial_penetration_mm=r["initial_penetration_mm"],fcl_check_mm=r["fcl_check_mm"],
                            peak_mm_mujoco=z["peak_displacement_mm"] if e=="mujoco" else ""))
    assert not orig and not mj and len(objects)==739
    write("gate_objects.csv",objects)
    if rr is None:  # Static feature extraction only, independent of interaction probes.
        return
    probes = []
    trials = defaultdict(list)
    for r in read(rr/"trials.csv"):
        trials[r["task"],r["case"]].append(r)
    for (t,c),rows in trials.items():
        (p,) = [r for r in rows if r["mode"]=="passive"]
        drop = [r for r in rows if r["mode"]=="drop"]
        clean = [r for r in drop if float(r["initial_penetration_mm"])<=5]
        probes.append(dict(task=t,case=c,engine="mujoco",passive3s_pass=int(p["passed"]=="True"),
                           passive3s_peak_mm=p["peak_penetration_mm"],passive3s_peak_speed_mps=p["peak_speed_mps"],
                           drop_n=len(drop),drop_pass=sum(r["passed"]=="True" for r in drop),
                           drop_initial_le5_n=len(clean),drop_initial_le5_pass=sum(r["passed"]=="True" for r in clean)))
    assert len(probes)==60 and sum(r["drop_n"] for r in probes)==359
    write("mj_probes.csv",probes)
    write("v1_notes.csv", read(rr/"interaction/six/engine_notes.csv"))


def inventory(r):
    t,c,e = key(r)
    expected = Counter(PARTS[t,e].split())
    allowed = set(expected)
    if t=="shiguan" and c=="P090":  # Both real front and wrist images show no cup.
        del expected["cup" if e=="v1" else "beaker"]
    seen = Counter(o for o in r["rendered"].split("|") if o in allowed)
    declared = Counter(o for o in r["inventory"].split("|") if o in allowed)
    assert seen == declared, (t,c,e,"inspect occluded or undeclared component")
    return "|".join(sorted((expected-seen).elements())), "|".join(sorted((seen-expected).elements()))


def values(obs, angle):
    return tuple(max(float(r[k]) for r in obs) for k in ("displacement_mm",angle,"initial_penetration_mm"))


def passed(v, limits=LIMITS):
    return int(v[0]<limits[0] and v[1]<limits[1] and v[2]<=limits[2])


def case_label(row,task):
    return (row["task"]+"/" if task=="all" else "")+row["case"]


def aggregate():
    inv = {key(r):r for r in read(HERE/"inventory.csv")}
    probes = {key(r):r for r in read(HERE/"mj_probes.csv")}
    notes = {(r["task"],r["case"],"v1"):r["message"] for r in read(HERE/"v1_notes.csv")}
    obs = defaultdict(list)
    for r in read(HERE/"gate_objects.csv"):
        obs[key(r)].append(r)
    assert obs.keys() == inv.keys() and len(obs)==120 and sum(map(len,obs.values()))==739
    cases=[]
    for k,objects in sorted(obs.items()):
        t,c,e=k
        assert inv[t,c,"v1"]["action_sha256"]==inv[t,c,"mujoco"]["action_sha256"]
        assert len({r["object"] for r in objects})==len(objects)
        missing,extra=inventory(inv[k])
        mm,a,p=values(objects,"functional_angle_deg")
        full=values(objects,"rotation_deg")
        fcl=[float(r["fcl_check_mm"]) for r in objects if r["fcl_check_mm"]]
        assert len(fcl)==(len(objects) if e=="v1" else 0)
        v=passed((mm,a,p))
        failures=[]
        warnings=[]
        for r in objects:
            name=r["object"]
            if float(r["displacement_mm"])>=LIMITS[0]: failures.append(name+":displacement")
            if float(r["functional_angle_deg"])>=LIMITS[1]: failures.append(name+":rotation")
            if float(r["initial_penetration_mm"])>LIMITS[2]: failures.append(name+":penetration")
            if float(r["functional_angle_deg"])<LIMITS[1]<=float(r["rotation_deg"]): warnings.append(name+":axial_spin")
        assert v==int(not failures)
        if p>0.5: warnings.append("native_penetration_gt_0.5mm")
        if missing: failures.append("missing:"+missing)
        if extra: failures.append("extra:"+extra)
        if k in notes: warnings.append("particle_collision_warning")
        row=dict(task=t,case=c,engine=e,physical_pass=v,full_rotation_pass=passed(full),
                 inventory_pass=int(not(missing or extra)),gate_pass=int(not failures),
                 missing=missing,extra=extra,failures="|".join(failures),warnings="|".join(warnings),
                 n_bodies=len(objects),n_shared=sum(int(r["shared"]) for r in objects),
                 position_mm_max=mm,strict_rotation_deg_max=full[1],functional_angle_deg_max=a,
                 penetration_mm_max=p,fcl_check_mm_max=max(fcl,default=""),
                 max_angle_body=max(objects,key=lambda r:float(r["functional_angle_deg"]))["object"])
        for name in next(iter(probes.values())):
            if name not in ("task","case","engine"):row[name]=probes.get(k,{}).get(name,"")
        cases.append(row)
    write("gate_cases.csv",cases)
    summary=[]
    sensitivity=[]
    for e in ENGINES:
        for t in (*TASKS,"all"):
            rows=[r for r in cases if r["engine"]==e and r["task"] in (TASKS if t=="all" else [t])]
            assert len(rows)==(60 if t=="all" else 20)
            s=dict(task=t,engine=e,n=len(rows))
            for col in ("physical_pass","full_rotation_pass","inventory_pass","gate_pass","n_bodies","n_shared",
                        "passive3s_pass","drop_n","drop_pass","drop_initial_le5_n","drop_initial_le5_pass"):
                s[col]=sum(int(r[col]) for r in rows) if all(r[col]!="" for r in rows) else ""
            for col in ("position_mm_max","strict_rotation_deg_max","functional_angle_deg_max","penetration_mm_max",
                        "fcl_check_mm_max","passive3s_peak_mm","passive3s_peak_speed_mps"):
                s[col]=max((float(r[col]) for r in rows if r[col]!=""),default="")
            s["gate_fail_cases"]="|".join(case_label(r,t) for r in rows if not r["gate_pass"])
            summary.append(s)
            for scope in ("all","shared"):
                selected=[[o for o in obs[key(r)] if scope=="all" or int(o["shared"])] for r in rows]
                assert all(selected)
                for angle in ("functional_angle_deg","rotation_deg"):
                    metrics=[values(group,angle) for group in selected]
                    for d,rot,pen in [LIMITS,(2,5,1),(3,5,1),(5,5,1),(10,2,1),(10,3,1),(10,10,1),
                                     (10,5,.1),(10,5,.25),(10,5,.5),(10,5,.75),(10,5,2)]:
                        passes=[passed(v,(d,rot,pen)) for v in metrics]
                        sensitivity.append(dict(task=t,engine=e,scope=scope,angle=angle,d_lt_mm=d,r_lt_deg=rot,p_le_mm=pen,
                            n=len(rows),physical_pass=sum(passes),gate_pass=sum(q*r["inventory_pass"] for q,r in zip(passes,rows)),
                            displacement_fail=sum(v[0]>=d for v in metrics),rotation_fail=sum(v[1]>=rot for v in metrics),
                            penetration_fail=sum(v[2]>pen for v in metrics),physical_fail_cases="|".join(
                            case_label(r,t) for q,r in zip(passes,rows) if not q)))
    write("gate_summary.csv",summary)
    write("gate_sensitivity.csv",sensitivity)
    for s in summary:
        print(s["task"],s["engine"],s["n"],s["physical_pass"],s["full_rotation_pass"],s["inventory_pass"],s["gate_pass"],s["gate_fail_cases"])


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,help="Path containing physics_objects.csv and physics/")
    parser.add_argument("--robosimready",type=Path,help="Path containing trials.csv and interaction/")
    args=parser.parse_args()
    if bool(args.results)!=bool(args.robosimready): parser.error("Pass both input paths or neither")
    if args.results: build_inputs(args.results,args.robosimready)
    aggregate()
