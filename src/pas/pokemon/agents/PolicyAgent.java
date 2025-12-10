package src.pas.pokemon.agents;


// SYSTEM IMPORTS
import net.sourceforge.argparse4j.inf.Namespace;

import edu.bu.pas.pokemon.agents.NeuralQAgent;
import edu.bu.pas.pokemon.agents.senses.SensorArray;
import edu.bu.pas.pokemon.core.Battle.BattleView;
import edu.bu.pas.pokemon.core.Move.MoveView;
import edu.bu.pas.pokemon.core.Pokemon.PokemonView;
import edu.bu.pas.pokemon.core.Team.TeamView;
import edu.bu.pas.pokemon.linalg.Matrix;
import edu.bu.pas.pokemon.nn.Model;
import edu.bu.pas.pokemon.nn.models.Sequential;
import edu.bu.pas.pokemon.nn.layers.Dense; // fully connected layer
import edu.bu.pas.pokemon.nn.layers.ReLU;  // some activations (below too)
import edu.bu.pas.pokemon.nn.layers.Tanh;
import edu.bu.pas.pokemon.nn.layers.Sigmoid;
import java.util.List;
import java.util.Random;
import edu.bu.pas.pokemon.training.data.ReplayBuffer;
import edu.bu.pas.pokemon.agents.rewards.RewardFunction;
import edu.bu.pas.pokemon.agents.rewards.RewardFunction.RewardType;
import edu.bu.pas.pokemon.utils.Pair;


// JAVA PROJECT IMPORTS
import src.pas.pokemon.senses.CustomSensorArray;


public class PolicyAgent
    extends NeuralQAgent
{
    private double epsilon = 0.2;
    private final double minEpsilon = 0.02;
    private final double epsilonDecay = 0.999;
    private final double initialEpsilon = 0.2;
    private static final boolean USE_SHALLOW = Boolean.parseBoolean(
        System.getProperty(
            "pokemon.shallowModel",
            System.getenv("POKEMON_SHALLOW_MODEL") == null ? "false" : System.getenv("POKEMON_SHALLOW_MODEL")
        )
    );
    private static final boolean USE_TRANSITION = Boolean.parseBoolean(
        System.getProperty(
            "pokemon.useTransition",
            System.getenv("POKEMON_USE_TRANSITION") == null ? "false" : System.getenv("POKEMON_USE_TRANSITION")
        )
    );

    public PolicyAgent()
    {
        super();
    }

    public void initializeSenses(Namespace args)
    {
        SensorArray modelSenses = new CustomSensorArray();

        this.setSensorArray(modelSenses);
    }

    @Override
    public void initialize(Namespace args)
    {
        // make sure you call this, this will call your initModel() and set a field
        // AND if the command line argument "inFile" is present will attempt to set
        // your model with the contents of that file.
        super.initialize(args);

        // what senses will your neural network have?
        this.initializeSenses(args);

        // do what you want just don't expect custom command line options to be available
        // when I'm testing your code
        this.epsilon = this.initialEpsilon;
    }

    @Override
    public Model initModel()
    {
        // TODO: create your neural network

        // currently this creates a one-hidden-layer network
        if(USE_SHALLOW)
        {
            Sequential qShallow = new Sequential();
            qShallow.add(new Dense(64, 64));
            qShallow.add(new ReLU());
            qShallow.add(new Dense(64, 1));
            return qShallow;
        }
        Sequential qFunction = new Sequential();
        qFunction.add(new Dense(64, 128));
        qFunction.add(new ReLU());
        qFunction.add(new Dense(128, 64));
        qFunction.add(new ReLU());
        qFunction.add(new Dense(64, 1));

        return qFunction;
    }

    @Override
    public Integer chooseNextPokemon(BattleView view)
    {
        // TODO: change this to something more intelligent!

        // find a pokemon that is alive
        TeamView team = this.getMyTeamView(view);
        double bestScore = Double.NEGATIVE_INFINITY;
        Integer bestIdx = null;
        for(int idx = 0; idx < team.size(); ++idx)
        {
            PokemonView candidate = team.getPokemonView(idx);
            if(!candidate.hasFainted())
            {
                double initHp = candidate.getInitialStat(edu.bu.pas.pokemon.core.enums.Stat.HP);
                double curHp = candidate.getCurrentStat(edu.bu.pas.pokemon.core.enums.Stat.HP);
                double score = initHp > 0 ? curHp / initHp : 0d;
                if(score > bestScore)
                {
                    bestScore = score;
                    bestIdx = idx;
                }
            }
        }
        return bestIdx;
    }

    @Override
    public MoveView getMove(BattleView view)
    {
        // TODO: change this to include random exploration during training and maybe use the transition model to make
        // good predictions?
        // if you choose to use the transition model you might want to also override the makeGroundTruth(...) method
        // to not use temporal difference learning

        // currently always tries to argmax the learned model
        // this is not a good idea to always do when training. When playing evaluation games you *do* want to always
        // argmax your model, but when training our model may not know anything yet! So, its a good idea to sometime
        // during training choose *not* to argmax the model and instead choose something new at random.

        // HOW that randomness works and how often you do it are up to you, but it *will* affect the quality of your
        // learned model whether you do it or not!
        List<MoveView> moves = this.getPotentialMoves(view);
        if(moves == null || moves.isEmpty())
        {
            return null;
        }
        Random rng = view.getRandom() == null ? new Random() : view.getRandom();
        MoveView chosen;
        if(rng.nextDouble() < this.epsilon)
        {
            chosen = moves.get(rng.nextInt(moves.size()));
        }
        else
        {
            chosen = this.argmax(view);
            if(USE_TRANSITION)
            {
                MoveView transitionChoice = this.argmaxWithTransition(view);
                if(transitionChoice != null)
                {
                    chosen = transitionChoice;
                }
            }
        }
        this.epsilon = Math.max(this.minEpsilon, this.epsilon * this.epsilonDecay);
        return chosen;
    }

    @Override
    public void afterGameEnds(BattleView view)
    {
        this.epsilon = this.initialEpsilon;
    }

    @Override
    public void train()
    {
        this.epsilon = this.initialEpsilon;
    }

    @Override
    public void eval()
    {
        this.epsilon = 0d;
    }

    @Override
    public Matrix makeGroundTruth(ReplayBuffer buffer,
                                  double discountFactor,
                                  RewardFunction rewardFunction)
    {
        int n = buffer.size();
        Matrix targets = Matrix.zeros(n, 1);
        for(int i = 0; i < n; i++)
        {
            BattleView state = buffer.getState(i);
            MoveView action = buffer.getAction(i);
            BattleView nextState = buffer.getNextState(i);
            double reward;
            RewardType type = rewardFunction.getType();
            if(type == RewardType.STATE)
            {
                reward = rewardFunction.getStateReward(state);
            }
            else if(type == RewardType.STATE_ACTION)
            {
                reward = rewardFunction.getStateActionReward(state, action);
            }
            else
            {
                reward = rewardFunction.getStateActionStateReward(state, action, nextState);
            }
            double target = reward;
            if(nextState != null && !nextState.isOver())
            {
                List<MoveView> nextMoves = this.getPotentialMoves(nextState);
                double best = Double.NEGATIVE_INFINITY;
                if(nextMoves != null && !nextMoves.isEmpty())
                {
                    for(MoveView mv : nextMoves)
                    {
                        double q = this.eval(nextState, mv);
                        if(q > best)
                        {
                            best = q;
                        }
                    }
                }
                if(best > Double.NEGATIVE_INFINITY)
                {
                    target += discountFactor * best;
                }
            }
            targets.set(i, 0, target);
        }
        return targets;
    }

    private MoveView argmaxWithTransition(BattleView view)
    {
        if(!USE_TRANSITION)
        {
            return null;
        }
        List<MoveView> moves = this.getPotentialMoves(view);
        if(moves == null || moves.isEmpty())
        {
            return null;
        }
        int myIdx = this.getMyTeamIdx();
        int oppIdx = (myIdx + 1) % 2;
        double bestVal = Double.NEGATIVE_INFINITY;
        MoveView bestMove = null;
        for(MoveView mv : moves)
        {
            if(mv.getCallbacks() != null && mv.getCallbacks().size() > 4)
            {
                double val = this.eval(view, mv);
                if(val > bestVal)
                {
                    bestVal = val;
                    bestMove = mv;
                }
                continue;
            }
            double expected = 0d;
            List<Pair<Double, BattleView>> outcomes = null;
            try
            {
                outcomes = mv.getPotentialEffects(view, myIdx, oppIdx);
            } catch(Throwable t)
            {
                outcomes = null;
            }
            if(outcomes == null || outcomes.isEmpty() || outcomes.size() > 64)
            {
                expected = this.eval(view, mv);
            }
            else
            {
                for(Pair<Double, BattleView> outcome : outcomes)
                {
                    double prob = outcome.getFirst();
                    BattleView next = outcome.getSecond();
                    double nextBest = 0d;
                    List<MoveView> nextMoves = this.getPotentialMoves(next);
                    if(nextMoves != null && !nextMoves.isEmpty())
                    {
                        double tmpBest = Double.NEGATIVE_INFINITY;
                        for(MoveView nm : nextMoves)
                        {
                            double v = this.eval(next, nm);
                            if(v > tmpBest)
                            {
                                tmpBest = v;
                            }
                        }
                        if(tmpBest > Double.NEGATIVE_INFINITY)
                        {
                            nextBest = tmpBest;
                        }
                    }
                    expected += prob * nextBest;
                }
            }
            if(expected > bestVal)
            {
                bestVal = expected;
                bestMove = mv;
            }
        }
        return bestMove;
    }

}
