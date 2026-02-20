import math
import random

from geometry_msgs.msg import Pose, PoseArray, Quaternion, Point

from .pf_base import PFLocaliserBase
from .util import rotateQuaternion, getHeading


class PFLocaliser(PFLocaliserBase):
       
    def __init__(self, logger, clock):
        # ----- Call the superclass constructor
        super().__init__(logger, clock)

        # Motion Model Noise
        self.ODOM_ROTATION_NOISE = 0.02
        self.ODOM_TRANSLATION_NOISE = 0.02
        self.ODOM_DRIFT_NOISE = 0.02

        # Particle count
        self.NUM_PARTICLES = 1000

        # Initial cloud noise (around 2D Pose Estimate)
        self.INIT_XY_STD = 0.5 # metres
        self.INIT_YAW_STD = math.radians(20) # radians

        # Roughening after resampling (to fight particle impoverishment)
        self.ROUGH_XY_STD = 0.02 # metres
        self.ROUGH_YAW_STD = math.radians(2) # radians

        # Kidnapped robot (Augmented MCL)
        self._w_slow = None 
        self._w_fast = None 
        self.ALPHA_SLOW = 0.001 
        self.ALPHA_FAST = 0.3
        self._rand_pose_max_tries = 2000

        # Pose estimation (cluster/bin) parameters
        self.EST_BIN_SIZE = 0.5     # metres: bin width for (x,y) clustering
        self.DOMINANCE_RATIO = 1.5  # top-bin count / second-bin count threshold

    # ------------------
    # Helper functions
    # ------------------
    def _wrap_angle(self, a):
        """Wrap angle to (-pi, pi]"""
        while a <= -math.pi:
            a += 2.0 * math.pi
        while a > math.pi:
            a -= 2.0 * math.pi 
        return a

    def _extract_pose(self, initialpose) -> Pose:
        """
        Accept PoseWithCovarianceStamped, PoseStamped, or Pose.
        """
        # PoseWithCovarianceStamped: msg.pose.pose
        if hasattr(initialpose, "pose") and hasattr(initialpose.pose, "pose"):
            return initialpose.pose.pose
        
        # PoseStamped: msg.pose
        if hasattr(initialpose, "pose"):
            return initialpose.pose
        
        # already a Pose
        return initialpose
    
    def _make_pose(self, x, y, yaw):
        p = Pose()
        p.position = Point()
        p.position.x = float(x)
        p.position.y = float(y)
        p.position.z = 0.0

        q = Quaternion()
        q.w = 1.0
        p.orientation = rotateQuaternion(q, float(yaw))
        return p

    def _roughen_pose(self, pose):
        """Add small Gaussian noise in x,y,yaw."""
        x = pose.position.x + random.gauss(0.0, self.ROUGH_XY_STD)
        y = pose.position.y + random.gauss(0.0, self.ROUGH_XY_STD)
        yaw = self._wrap_angle(getHeading(pose.orientation) + random.gauss(0.0, self.ROUGH_YAW_STD))
        return self._make_pose(x, y, yaw)

    def _random_free_pose(self):
        """Sample a random Pose in free space from the occupancy grid."""
        grid = self.occupancy_map 
        if grid is None:
            # Fallback if map not available
            return self._make_pose(
                random.uniform(-1.0, 1.0),
                random.uniform(-1.0, 1.0),
                random.uniform(-math.pi, math.pi)
            )

        w = int(grid.info.width)
        h = int(grid.info.height)
        res = float(grid.info.resolution)
        origin = grid.info.origin.position # assume no rotation
        data = grid.data 

        # Prefer strictly-free (==0). If that fails, allow unknown/free-ish (<50).
        for strict_free in (True, False):
            for _ in range(self._rand_pose_max_tries):
                mx = random.randrange(0, w)
                my = random.randrange(0, h)
                occ = data[my * w + mx]

                if strict_free:
                    if occ != 0:
                        continue
                else:
                    if occ >= 50:
                        continue

                x = float(origin.x) + (mx + 0.5) * res
                y = float(origin.y) + (my + 0.5) * res
                yaw = random.uniform(-math.pi, math.pi)
                return self._make_pose(x, y, yaw)

        # Last resort: just return origin
        return self._make_pose(float(origin.x), float(origin.y), random.uniform(-math.pi, math.pi))

    def _systematic_resample(self, poses, weights):
        """Low-variance systematic resampling."""
        M = len(poses)
        if M == 0:
            return []

        total = float(sum(weights))
        if total <= 0.0 or (not math.isfinite(total)):
            weights = [1.0 / M] * M
        else:
            weights = [w / total for w in weights]

        # CDF
        cdf = [0.0] * M
        c = 0.0
        for i, w in enumerate(weights):
            c += w
            cdf[i] = c

        step = 1.0 / M
        r = random.random() * step
        i = 0
        out = []

        for j in range(M):
            u = r + j * step
            while u > cdf[i]:
                i += 1
                if i >= M:
                    i = M - 1
                    break

            src = poses[i]
            p = Pose()
            p.position = Point()
            p.position.x = src.position.x
            p.position.y = src.position.y
            p.position.z = 0.0

            p.orientation = Quaternion()
            p.orientation.x = src.orientation.x
            p.orientation.y = src.orientation.y
            p.orientation.z = src.orientation.z
            p.orientation.w = src.orientation.w
            out.append(p)

        return out
    
    def initialise_particle_cloud(self, initialpose):
        """
        Create a cloud around the provided initial pose (Gaussian noise).
        """
        # Reset kidnapped state
        self._w_slow = None 
        self._w_fast = None 

        cloud = PoseArray()
        cloud.header.frame_id = "map"

        pose0 = self._extract_pose(initialpose)
        x0 = pose0.position.x
        y0 = pose0.position.y 
        yaw0 = getHeading(pose0.orientation)

        poses = []
        for _ in range(self.NUM_PARTICLES):
            x = random.gauss(x0, self.INIT_XY_STD)
            y = random.gauss(y0, self.INIT_XY_STD)
            yaw = self._wrap_angle(random.gauss(yaw0, self.INIT_YAW_STD))
            poses.append(self._make_pose(x, y, yaw))
        
        cloud.poses = poses
        return cloud 

    def update_particle_cloud(self, scan):
        """
        Weight particles using sensor model, then systematic resampling.
        Then apply kidnapped recovery by injecting random particles (Augmented MCL).
        """
        poses = list(self.particlecloud.poses)
        n = len(poses)
        if n == 0:
            return self.particlecloud 

        # 1) Weight each particle using the sensor model
        weights = [0.0] * n
        w_sum = 0.0

        for i, p in enumerate(poses):
            try:
                w = float(self.sensor_model.get_weight(scan, p))
            except Exception:
                w = 0.0

            if (not math.isfinite(w)) or w < 0.0:
                w = 0.0

            weights[i] = w 
            w_sum += w 

        mean_w = w_sum / n 

        # 2) Augmented MCL running averages
        if self._w_slow is None:
            self._w_slow = mean_w
        else:
            self._w_slow += self.ALPHA_SLOW * (mean_w - self._w_slow)

        if self._w_fast is None:
            self._w_fast = mean_w
        else:
            self._w_fast += self.ALPHA_FAST * (mean_w - self._w_fast)

        # 3) Random injection probability
        if (self._w_slow is None) or (self._w_slow <= 0.0) or (not math.isfinite(self._w_slow)):
            p_rand = 1.0
        else:
            ratio = 0.0
            if self._w_fast is not None and math.isfinite(self._w_fast):
                ratio = self._w_fast / self._w_slow
            p_rand = 1.0 - ratio
            if p_rand < 0.0:
                p_rand = 0.0
            if p_rand > 1.0:
                p_rand = 1.0
        
        p_rand = min(p_rand, 0.5)
        
        # 4) Resample
        resampled = self._systematic_resample(poses, weights)

        # 5) Roughening after resampling (keeps diversity)
        resampled = [self._roughen_pose(p) for p in resampled]

        # 6) Inject random particles for kidnapped recovery
        if p_rand > 0.0:
            k = int(round(p_rand * n))
            if k > 0:
                if k > n:
                    k = n
                idxs = random.sample(range(n), k)
                for j in idxs:
                    resampled[j] = self._random_free_pose()
        
        self.particlecloud.poses = resampled 
        return self.particlecloud 
        
    def estimate_pose(self):
        """
        Estimate robot pose from particle cloud using a simple mode-seeking strategy:
            1) Coarse binning in (x,y)
            2) Select densest bin (dominant hypothesis)
            3) Return mean pose within that bin
        """
        if self.particlecloud is None or len(self.particlecloud.poses) == 0:
            return Pose()
        
        poses = self.particlecloud.poses 

        bin_size = float(self.EST_BIN_SIZE) 
        dominance_ratio = float(self.DOMINANCE_RATIO)

        # 1) Bin particles in (x,y)
        bins = {}  # (bx, by) -> list of indices
        for i, p in enumerate(poses):
            bx = int(math.floor(p.position.x / bin_size))
            by = int(math.floor(p.position.y / bin_size))
            bins.setdefault((bx, by), []).append(i)
        
        if not bins:
            return Pose()

        # 2) Get top two bins by population
        sorted_bins = sorted(bins.items(), key=lambda kv: len(kv[1]), reverse=True)
        _, top_idxs = sorted_bins[0]
        top_count = len(top_idxs)
        second_count = len(sorted_bins[1][1]) if len(sorted_bins) > 1 else 0

        dominant = (second_count == 0) or (top_count / max(1, second_count) >= dominance_ratio)

        # Mean position within the densest bin (always)
        mx = my = 0.0
        for i in top_idxs:
            mx += poses[i].position.x
            my += poses[i].position.y
        n = float(len(top_idxs))
        mx /= n
        my /= n

        # Orientation: use a stable representative if the hypothesis isn't clearly dominant
        ref_q = poses[top_idxs[0]].orientation
        if not dominant:
            est = Pose()
            est.position.x = float(mx)
            est.position.y = float(my)
            est.position.z = 0.0
            est.orientation.x = float(ref_q.x)
            est.orientation.y = float(ref_q.y)
            est.orientation.z = float(ref_q.z)
            est.orientation.w = float(ref_q.w)
            return est

        # 3) Dominant hypothesis: sign-corrected quaternion mean within densest bin
        qx = qy = qz = qw = 0.0
        for i in top_idxs:
            q = poses[i].orientation
            # Align quaternion hemisphere to avoid cancellation (q and -q are equivalent)
            dot = (q.x * ref_q.x) + (q.y * ref_q.y) + (q.z * ref_q.z) + (q.w * ref_q.w)
            if dot < 0.0:
                qx += -q.x
                qy += -q.y
                qz += -q.z
                qw += -q.w
            else:
                qx += q.x
                qy += q.y
                qz += q.z
                qw += q.w

        qx /= n
        qy /= n
        qz /= n
        qw /= n

        # Renormalise quaternion
        qnorm = math.sqrt(qx*qx + qy*qy + qz*qz + qw*qw)
        if qnorm > 1e-9:
            qx /= qnorm
            qy /= qnorm
            qz /= qnorm
            qw /= qnorm
        else:
            # Fallback to representative orientation if degenerate
            qx, qy, qz, qw = ref_q.x, ref_q.y, ref_q.z, ref_q.w

        est = Pose()
        est.position.x = float(mx)
        est.position.y = float(my)
        est.position.z = 0.0
        est.orientation.x = float(qx)
        est.orientation.y = float(qy)
        est.orientation.z = float(qz)
        est.orientation.w = float(qw)
        return est